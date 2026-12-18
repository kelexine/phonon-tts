// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Moonshine Streaming autoregressive decoder with partial RoPE, KV cache, and cross-attention.

use crate::error::Result;
use crate::stt::config::{MoonshineModelConfig, SttQuantMode};
use crate::stt::layers::{
    LinearLayer, TensorMap, layer_norm_rows, silu_inplace, softmax_inplace, take_f32_vec,
};

struct DecoderLayer {
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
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
    self_k: Vec<f32>, // [steps, hidden_size]
    self_v: Vec<f32>,
    cross_k: Vec<f32>, // [enc_len, hidden_size]
    cross_v: Vec<f32>,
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
        let rotary_dim = (cfg.head_dim as f32 * cfg.rope_parameters.partial_rotary_factor) as usize;
        Ok(Self {
            hidden_size: d,
            intermediate_size: inter,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            rotary_dim,
            rope_theta: cfg.rope_parameters.rope_theta,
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
        x: &[f32],
        pos: usize,
        enc_len: usize,
        cache: &mut LayerCache,
    ) -> Result<Vec<f32>> {
        let d = self.hidden_size;
        let normed = layer_norm_rows(x, d, &self.input_ln, 0.0, 1e-5);

        let mut q = self.self_q.forward_2d(&normed, 1, d)?;
        let mut k = self.self_k.forward_2d(&normed, 1, d)?;
        let v = self.self_v.forward_2d(&normed, 1, d)?;

        apply_partial_rope_single(
            &mut q,
            self.num_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta,
            pos,
        );
        apply_partial_rope_single(
            &mut k,
            self.num_heads,
            self.head_dim,
            self.rotary_dim,
            self.rope_theta,
            pos,
        );

        cache.self_k.extend_from_slice(&k);
        cache.self_v.extend_from_slice(&v);
        let self_len = pos + 1;

        let self_attn = single_query_attention(
            &q,
            &cache.self_k,
            &cache.self_v,
            self_len,
            self.num_heads,
            self.head_dim,
        );
        let self_proj = self.self_o.forward_2d(&self_attn, 1, d)?;
        let mut h: Vec<f32> = x.iter().zip(&self_proj).map(|(&a, &b)| a + b).collect();

        // Cross-attention against cached encoder K/V
        let post = layer_norm_rows(&h, d, &self.post_attn_ln, 0.0, 1e-5);
        let cq = self.cross_q.forward_2d(&post, 1, d)?;
        let cross_attn = single_query_attention(
            &cq,
            &cache.cross_k,
            &cache.cross_v,
            enc_len,
            self.num_heads,
            self.head_dim,
        );
        let cross_proj = self.cross_o.forward_2d(&cross_attn, 1, d)?;
        for (dst, &val) in h.iter_mut().zip(&cross_proj) {
            *dst += val;
        }

        // SwiGLU-style MLP: fc1 -> chunk(2) -> silu(gate) * hidden -> fc2
        let mlp_in = layer_norm_rows(&h, d, &self.final_ln, 0.0, 1e-5);
        let fc1_out = self.fc1.forward_2d(&mlp_in, 1, d)?;
        let (hidden_part, gate_part) = fc1_out.split_at(self.intermediate_size);
        let mut gate = gate_part.to_vec();
        silu_inplace(&mut gate);
        let gated: Vec<f32> = hidden_part
            .iter()
            .zip(&gate)
            .map(|(&a, &b)| a * b)
            .collect();
        let mlp_out = self.fc2.forward_2d(&gated, 1, self.intermediate_size)?;
        for (dst, &val) in h.iter_mut().zip(&mlp_out) {
            *dst += val;
        }
        Ok(h)
    }
}

fn single_query_attention(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    kv_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let d = num_heads * head_dim;
    let scaling = (head_dim as f32).powf(-0.5);
    let mut out = vec![0.0_f32; d];
    let mut scores = Vec::with_capacity(kv_len);

    for h in 0..num_heads {
        let h_off = h * head_dim;
        let q_vec = &q[h_off..h_off + head_dim];

        scores.clear();
        for t in 0..kv_len {
            let k_vec = &k_all[t * d + h_off..t * d + h_off + head_dim];
            let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
            scores.push(dot * scaling);
        }
        softmax_inplace(&mut scores);

        let dst = &mut out[h_off..h_off + head_dim];
        for (t, &prob) in scores.iter().enumerate() {
            let v_vec = &v_all[t * d + h_off..t * d + h_off + head_dim];
            for (idx, &vv) in v_vec.iter().enumerate() {
                dst[idx] += prob * vv;
            }
        }
    }
    out
}

fn apply_partial_rope_single(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    pos: usize,
) {
    let half = rotary_dim / 2;
    for h in 0..num_heads {
        let head = &mut x[h * head_dim..h * head_dim + rotary_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
            let angle = pos as f32 * freq;
            let (sin_a, cos_a) = angle.sin_cos();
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
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(tensors, idx, cfg, quant)?);
        }
        Ok(Self {
            bos_token_id: cfg.bos_token_id,
            eos_token_id: cfg.eos_token_id,
            hidden_size: d,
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

        let mut tokens = Vec::new();
        let mut current_tok = self.bos_token_id;

        for pos in 0..max_tokens.max(1) {
            let emb_off = current_tok as usize * self.hidden_size;
            let mut h = self.embed_tokens[emb_off..emb_off + self.hidden_size].to_vec();

            for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
                h = layer.step(&h, pos, usable_enc_len, cache)?;
            }

            let normed = layer_norm_rows(&h, self.hidden_size, &self.final_norm, 0.0, 1e-5);
            let logits = self.proj_out.forward_2d(&normed, 1, self.hidden_size)?;
            let next_tok = argmax_u32(&logits);
            if next_tok == self.eos_token_id {
                break;
            }
            tokens.push(next_tok);
            current_tok = next_tok;
        }

        Ok(tokens)
    }
}

fn argmax_u32(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_rope_rotates_only_rotary_prefix() {
        let mut vec = vec![1.0_f32; 40];
        apply_partial_rope_single(&mut vec, 1, 40, 32, 10000.0, 3);
        // Trailing 8 dims must remain untouched.
        assert!(vec[32..40].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        // Prefix dims at pos=3 must be rotated away from 1.0.
        assert!((vec[0] - 1.0).abs() > 1e-3);
    }
}
