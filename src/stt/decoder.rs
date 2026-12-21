// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Moonshine Streaming autoregressive decoder with precomputed RoPE, scratch buffers, and KV cache.

use crate::error::Result;
use crate::stt::config::{MoonshineModelConfig, SttQuantMode};
use crate::stt::layers::{
    LinearLayer, TensorMap, dot_f32, layer_norm_rows_into, silu_inplace, softmax_inplace,
    take_f32_vec,
};

struct DecoderLayer {
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    input_ln: Vec<f32>,
    post_attn_ln: Vec<f32>,
    final_ln: Vec<f32>,
    self_q: LinearLayer,
    self_k: LinearLayer,
    self_v: LinearLayer,
    self_o: LinearLayer,
    cross_q: LinearLayer,
    cross_k: LinearLayer,
    cross_v: LinearLayer,
    cross_o: LinearLayer,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

struct LayerCache {
    self_k: Vec<f32>,
    self_v: Vec<f32>,
    cross_k: Vec<f32>,
    cross_v: Vec<f32>,
}

/// Reusable per-utterance scratch buffers to avoid allocations inside the token decode loop.
struct DecoderScratch {
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    fc1_out: Vec<f32>,
    gated: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    cos_sin: Vec<(f32, f32)>,
}

impl DecoderScratch {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        vocab_size: usize,
        rotary_dim: usize,
    ) -> Self {
        Self {
            normed: vec![0.0; hidden_size],
            q: vec![0.0; hidden_size],
            k: vec![0.0; hidden_size],
            v: vec![0.0; hidden_size],
            attn_out: vec![0.0; hidden_size],
            proj: vec![0.0; hidden_size],
            fc1_out: vec![0.0; intermediate_size * 2],
            gated: vec![0.0; intermediate_size],
            logits: vec![0.0; vocab_size],
            scores: Vec::with_capacity(256),
            cos_sin: vec![(0.0, 0.0); rotary_dim / 2],
        }
    }
}

impl DecoderLayer {
    fn load(
        tensors: &TensorMap,
        idx: usize,
        cfg: &MoonshineModelConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let p = format!("model.decoder.layers.{idx}");
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let rotary_dim =
            compute_rotary_dim(cfg.head_dim, cfg.rope_parameters.partial_rotary_factor)?;
        Ok(Self {
            hidden_size: d,
            intermediate_size: inter,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            rotary_dim,
            input_ln: take_f32_vec(tensors, &format!("{p}.input_layernorm.weight"), (d,))?,
            post_attn_ln: take_f32_vec(
                tensors,
                &format!("{p}.post_attention_layernorm.weight"),
                (d,),
            )?,
            final_ln: take_f32_vec(tensors, &format!("{p}.final_layernorm.weight"), (d,))?,
            self_q: LinearLayer::load(
                tensors,
                &format!("{p}.self_attn.q_proj"),
                d,
                d,
                false,
                quant,
            )?,
            self_k: LinearLayer::load(
                tensors,
                &format!("{p}.self_attn.k_proj"),
                d,
                d,
                false,
                quant,
            )?,
            self_v: LinearLayer::load(
                tensors,
                &format!("{p}.self_attn.v_proj"),
                d,
                d,
                false,
                quant,
            )?,
            self_o: LinearLayer::load(
                tensors,
                &format!("{p}.self_attn.o_proj"),
                d,
                d,
                false,
                quant,
            )?,
            cross_q: LinearLayer::load(
                tensors,
                &format!("{p}.encoder_attn.q_proj"),
                d,
                d,
                false,
                quant,
            )?,
            cross_k: LinearLayer::load(
                tensors,
                &format!("{p}.encoder_attn.k_proj"),
                d,
                d,
                false,
                quant,
            )?,
            cross_v: LinearLayer::load(
                tensors,
                &format!("{p}.encoder_attn.v_proj"),
                d,
                d,
                false,
                quant,
            )?,
            cross_o: LinearLayer::load(
                tensors,
                &format!("{p}.encoder_attn.o_proj"),
                d,
                d,
                false,
                quant,
            )?,
            fc1: LinearLayer::load(tensors, &format!("{p}.mlp.fc1"), d, inter * 2, true, quant)?,
            fc2: LinearLayer::load(tensors, &format!("{p}.mlp.fc2"), inter, d, true, quant)?,
        })
    }

    fn init_cross_cache(&self, enc: &[f32], enc_len: usize) -> Result<LayerCache> {
        let cross_k = self.cross_k.forward_2d(enc, enc_len, self.hidden_size)?;
        let cross_v = self.cross_v.forward_2d(enc, enc_len, self.hidden_size)?;
        Ok(LayerCache {
            self_k: Vec::new(),
            self_v: Vec::new(),
            cross_k,
            cross_v,
        })
    }

    fn step(
        &self,
        h: &mut [f32],
        pos: usize,
        enc_len: usize,
        cache: &mut LayerCache,
        sc: &mut DecoderScratch,
    ) -> Result<()> {
        let d = self.hidden_size;
        layer_norm_rows_into(h, d, &self.input_ln, 0.0, 1e-5, &mut sc.normed);

        self.self_q.forward_1d(&sc.normed, &mut sc.q)?;
        self.self_k.forward_1d(&sc.normed, &mut sc.k)?;
        self.self_v.forward_1d(&sc.normed, &mut sc.v)?;

        apply_rotary_cached(
            &mut sc.q,
            self.num_heads,
            self.head_dim,
            self.rotary_dim,
            &sc.cos_sin,
        );
        apply_rotary_cached(
            &mut sc.k,
            self.num_heads,
            self.head_dim,
            self.rotary_dim,
            &sc.cos_sin,
        );

        cache.self_k.extend_from_slice(&sc.k);
        cache.self_v.extend_from_slice(&sc.v);

        single_query_attention_into(
            &sc.q,
            &cache.self_k,
            &cache.self_v,
            pos + 1,
            self.num_heads,
            self.head_dim,
            &mut sc.scores,
            &mut sc.attn_out,
        );
        self.self_o.forward_1d(&sc.attn_out, &mut sc.proj)?;
        for (dst, &val) in h.iter_mut().zip(&sc.proj) {
            *dst += val;
        }

        layer_norm_rows_into(h, d, &self.post_attn_ln, 0.0, 1e-5, &mut sc.normed);
        self.cross_q.forward_1d(&sc.normed, &mut sc.q)?;
        single_query_attention_into(
            &sc.q,
            &cache.cross_k,
            &cache.cross_v,
            enc_len,
            self.num_heads,
            self.head_dim,
            &mut sc.scores,
            &mut sc.attn_out,
        );
        self.cross_o.forward_1d(&sc.attn_out, &mut sc.proj)?;
        for (dst, &val) in h.iter_mut().zip(&sc.proj) {
            *dst += val;
        }

        layer_norm_rows_into(h, d, &self.final_ln, 0.0, 1e-5, &mut sc.normed);
        self.fc1.forward_1d(&sc.normed, &mut sc.fc1_out)?;
        let (hidden_part, gate_part) = sc.fc1_out.split_at(self.intermediate_size);
        sc.gated.copy_from_slice(gate_part);
        silu_inplace(&mut sc.gated);
        for (dst, &hp) in sc.gated.iter_mut().zip(hidden_part) {
            *dst *= hp;
        }
        self.fc2.forward_1d(&sc.gated, &mut sc.proj)?;
        for (dst, &val) in h.iter_mut().zip(&sc.proj) {
            *dst += val;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn single_query_attention_into(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    kv_len: usize,
    num_heads: usize,
    head_dim: usize,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) {
    let d = num_heads * head_dim;
    let scaling = (head_dim as f32).powf(-0.5);
    out.fill(0.0);

    for h in 0..num_heads {
        let h_off = h * head_dim;
        let q_vec = &q[h_off..h_off + head_dim];

        scores.clear();
        for t in 0..kv_len {
            let k_vec = &k_all[t * d + h_off..t * d + h_off + head_dim];
            scores.push(dot_f32(q_vec, k_vec) * scaling);
        }
        softmax_inplace(scores);

        let dst = &mut out[h_off..h_off + head_dim];
        for (t, &prob) in scores.iter().enumerate() {
            let v_vec = &v_all[t * d + h_off..t * d + h_off + head_dim];
            for (idx, &vv) in v_vec.iter().enumerate() {
                dst[idx] += prob * vv;
            }
        }
    }
}

fn fill_rope_cos_sin(inv_freq: &[f32], pos: usize, out: &mut [(f32, f32)]) {
    let p = pos as f32;
    for (&freq, dst) in inv_freq.iter().zip(out.iter_mut()) {
        let (s, c) = (p * freq).sin_cos();
        *dst = (c, s);
    }
}

fn apply_rotary_cached(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    cos_sin: &[(f32, f32)],
) {
    for h in 0..num_heads {
        let head = &mut x[h * head_dim..h * head_dim + rotary_dim];
        for (i, &(cos_a, sin_a)) in cos_sin.iter().enumerate() {
            let x0 = head[2 * i];
            let x1 = head[2 * i + 1];
            head[2 * i] = x0 * cos_a - x1 * sin_a;
            head[2 * i + 1] = x1 * cos_a + x0 * sin_a;
        }
    }
}

/// 6-layer autoregressive Moonshine Streaming decoder.
pub struct MoonshineDecoder {
    bos_token_id: u32,
    eos_token_id: u32,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rotary_dim: usize,
    inv_freq: Vec<f32>,
    max_pos: usize,
    pos_emb: Vec<f32>,
    embed_tokens: Vec<f32>,
    layers: Vec<DecoderLayer>,
    final_norm: Vec<f32>,
    proj_out: LinearLayer,
}

impl MoonshineDecoder {
    /// Load decoder weights from `tensors`.
    pub fn load(
        tensors: &TensorMap,
        cfg: &MoonshineModelConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let rotary_dim =
            compute_rotary_dim(cfg.head_dim, cfg.rope_parameters.partial_rotary_factor)?;
        let inv_freq: Vec<f32> = (0..rotary_dim / 2)
            .map(|i| {
                1.0 / cfg
                    .rope_parameters
                    .rope_theta
                    .powf((2 * i) as f32 / rotary_dim as f32)
            })
            .collect();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(tensors, idx, cfg, quant)?);
        }
        Ok(Self {
            bos_token_id: cfg.bos_token_id,
            eos_token_id: cfg.eos_token_id,
            hidden_size: d,
            intermediate_size: cfg.intermediate_size,
            vocab_size: cfg.vocab_size,
            rotary_dim,
            inv_freq,
            max_pos: cfg.max_position_embeddings,
            pos_emb: take_f32_vec(
                tensors,
                "model.decoder.pos_emb.weight",
                (cfg.max_position_embeddings, d),
            )?,
            embed_tokens: take_f32_vec(
                tensors,
                "model.decoder.embed_tokens.weight",
                (cfg.vocab_size, d),
            )?,
            layers,
            final_norm: take_f32_vec(tensors, "model.decoder.norm.weight", (d,))?,
            proj_out: LinearLayer::load(tensors, "proj_out", d, cfg.vocab_size, false, quant)?,
        })
    }

    /// Greedily decode token IDs from encoder hidden states `[enc_len, hidden_size]`.
    pub fn decode_greedy(
        &self,
        enc_hidden: &[f32],
        enc_len: usize,
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        if enc_len == 0 {
            return Ok(Vec::new());
        }
        let usable_enc_len = enc_len.min(self.max_pos);
        let mut adapted = enc_hidden[..usable_enc_len * self.hidden_size].to_vec();
        for (dst, &pe) in adapted
            .iter_mut()
            .zip(&self.pos_emb[..usable_enc_len * self.hidden_size])
        {
            *dst += pe;
        }

        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            caches.push(layer.init_cross_cache(&adapted, usable_enc_len)?);
        }

        let mut scratch = DecoderScratch::new(
            self.hidden_size,
            self.intermediate_size,
            self.vocab_size,
            self.rotary_dim,
        );
        let mut h = vec![0.0_f32; self.hidden_size];
        let mut tokens = Vec::new();
        let mut current_tok = self.bos_token_id;

        let mut stopped_early = false;
        for pos in 0..max_tokens.max(1) {
            let emb_off = current_tok as usize * self.hidden_size;
            h.copy_from_slice(&self.embed_tokens[emb_off..emb_off + self.hidden_size]);
            fill_rope_cos_sin(&self.inv_freq, pos, &mut scratch.cos_sin);

            for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
                layer.step(&mut h, pos, usable_enc_len, cache, &mut scratch)?;
            }

            layer_norm_rows_into(
                &h,
                self.hidden_size,
                &self.final_norm,
                0.0,
                1e-5,
                &mut scratch.normed,
            );
            self.proj_out
                .forward_1d(&scratch.normed, &mut scratch.logits)?;
            let Some(next_tok) = argmax_u32(&scratch.logits) else {
                tracing::warn!(pos, "non-finite logits encountered; stopping decode");
                stopped_early = true;
                break;
            };
            if next_tok == self.eos_token_id {
                stopped_early = true;
                break;
            }
            tokens.push(next_tok);
            if let Some(trim_to) = find_repeating_ngram_trim(&tokens, 12, 3, 5) {
                tokens.truncate(trim_to);
                stopped_early = true;
                break;
            }
            current_tok = next_tok;
        }
        if !stopped_early && !tokens.is_empty() {
            tracing::debug!(max_tokens, "decoder hit max_tokens cap before EOS");
        }

        Ok(tokens)
    }
}

fn compute_rotary_dim(head_dim: usize, partial_rotary_factor: f32) -> Result<usize> {
    let dim = ((head_dim as f64) * f64::from(partial_rotary_factor)).round() as usize;
    if dim == 0 || !dim.is_multiple_of(2) || dim > head_dim {
        return Err(crate::error::Error::InvalidArgument(format!(
            "invalid rotary_dim {dim} for head_dim={head_dim}, partial_rotary_factor={partial_rotary_factor}"
        )));
    }
    Ok(dim)
}

/// If the tail of `tokens` repeats the same `n`-token phrase (`1 <= n <= max_n`)
/// consecutively (`min_unigram_repeats` for `n == 1`, `min_ngram_repeats` for `n >= 2`),
/// return the truncated length keeping one copy.
fn find_repeating_ngram_trim(
    tokens: &[u32],
    max_n: usize,
    min_ngram_repeats: usize,
    min_unigram_repeats: usize,
) -> Option<usize> {
    let len = tokens.len();
    for n in 1..=max_n {
        let min_repeats = if n == 1 {
            min_unigram_repeats
        } else {
            min_ngram_repeats
        };
        let total = n * min_repeats;
        if total > len {
            continue;
        }
        let base = &tokens[len - n..len];
        let mut matched = true;
        for r in 2..=min_repeats {
            let start = len - r * n;
            if &tokens[start..start + n] != base {
                matched = false;
                break;
            }
        }
        if matched {
            return Some(len - total + n);
        }
    }
    None
}

fn argmax_u32(logits: &[f32]) -> Option<u32> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    best_idx.map(|i| i as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_rope_rotates_only_rotary_prefix() {
        let mut vec = vec![1.0_f32; 40];
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / 10000.0_f32.powf((2 * i) as f32 / 32.0))
            .collect();
        let mut cos_sin = vec![(0.0, 0.0); 16];
        fill_rope_cos_sin(&inv_freq, 3, &mut cos_sin);
        apply_rotary_cached(&mut vec, 1, 40, 32, &cos_sin);
        assert!(vec[32..40].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!((vec[0] - 1.0).abs() > 1e-3);
    }

    #[test]
    fn repeating_ngram_guard_trims_phrase_loops() {
        let tokens = vec![10, 20, 30, 40, 20, 30, 40, 20, 30, 40];
        let trim_to = find_repeating_ngram_trim(&tokens, 12, 3, 5);
        assert_eq!(trim_to, Some(4));
        assert_eq!(&tokens[..trim_to.unwrap()], &[10, 20, 30, 40]);

        let normal = vec![10, 20, 30, 40, 20, 30];
        assert_eq!(find_repeating_ngram_trim(&normal, 12, 3, 5), None);

        // "no no no" (3 repeats of 1 token) is preserved; 5 consecutive repeats trigger trim.
        assert_eq!(find_repeating_ngram_trim(&[7, 7, 7], 12, 3, 5), None);
        assert_eq!(
            find_repeating_ngram_trim(&[7, 7, 7, 7, 7], 12, 3, 5),
            Some(1)
        );
    }

    #[test]
    fn argmax_ignores_nan_and_handles_all_non_finite() {
        assert_eq!(argmax_u32(&[f32::NAN, 1.0, 3.0, f32::INFINITY]), Some(2));
        assert_eq!(argmax_u32(&[f32::NAN, f32::NEG_INFINITY]), None);
    }

    #[test]
    fn rope_preserves_dot_product_under_relative_position_shift() {
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / 10000.0_f32.powf((2 * i) as f32 / 32.0))
            .collect();
        let q_base: Vec<f32> = (0..40).map(|i| (i as f32 * 0.13).sin()).collect();
        let k_base: Vec<f32> = (0..40).map(|i| (i as f32 * 0.29).cos()).collect();

        let apply_at = |base: &[f32], pos: usize| -> Vec<f32> {
            let mut v = base.to_vec();
            let mut cs = vec![(0.0, 0.0); 16];
            fill_rope_cos_sin(&inv_freq, pos, &mut cs);
            apply_rotary_cached(&mut v, 1, 40, 32, &cs);
            v
        };

        let q1 = apply_at(&q_base, 10);
        let k1 = apply_at(&k_base, 4);
        let q2 = apply_at(&q_base, 25);
        let k2 = apply_at(&k_base, 19);
        let d1: f32 = q1.iter().zip(&k1).map(|(a, b)| a * b).sum();
        let d2: f32 = q2.iter().zip(&k2).map(|(a, b)| a * b).sum();
        assert!(
            (d1 - d2).abs() < 1e-4,
            "RoPE shift changed dot product: {d1} vs {d2}"
        );
    }
}
