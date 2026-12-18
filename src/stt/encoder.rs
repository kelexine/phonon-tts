// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Moonshine Streaming 6-layer ergodic sliding-window Transformer encoder.

use crate::error::Result;
use crate::stt::config::{MoonshineEncoderConfig, SttQuantMode};
use crate::stt::layers::{
    LinearLayer, TensorMap, gelu_inplace, layer_norm_rows, softmax_inplace, take_f32_vec,
};

struct EncoderAttention {
    num_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    scaling: f32,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
}

impl EncoderAttention {
    fn load(
        tensors: &TensorMap,
        prefix: &str,
        cfg: &MoonshineEncoderConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        Ok(Self {
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            hidden_size: d,
            scaling: (cfg.head_dim as f32).powf(-0.5),
            q_proj: LinearLayer::load(tensors, &format!("{prefix}.q_proj"), d, d, false, quant)?,
            k_proj: LinearLayer::load(tensors, &format!("{prefix}.k_proj"), d, d, false, quant)?,
            v_proj: LinearLayer::load(tensors, &format!("{prefix}.v_proj"), d, d, false, quant)?,
            o_proj: LinearLayer::load(tensors, &format!("{prefix}.o_proj"), d, d, false, quant)?,
        })
    }

    fn forward(&self, hidden: &[f32], seq_len: usize, window: [usize; 2]) -> Result<Vec<f32>> {
        let q = self.q_proj.forward_2d(hidden, seq_len, self.hidden_size)?;
        let k = self.k_proj.forward_2d(hidden, seq_len, self.hidden_size)?;
        let v = self.v_proj.forward_2d(hidden, seq_len, self.hidden_size)?;

        let [left_win, right_win] = window;
        let mut attn_out = vec![0.0_f32; seq_len * self.hidden_size];
        let mut scores = Vec::with_capacity(left_win + right_win + 1);

        for t_q in 0..seq_len {
            let kv_start = t_q.saturating_sub(left_win.saturating_sub(1));
            let kv_end = (t_q + right_win.max(1)).min(seq_len);

            for h in 0..self.num_heads {
                let h_off = h * self.head_dim;
                let q_vec = &q[t_q * self.hidden_size + h_off
                    ..t_q * self.hidden_size + h_off + self.head_dim];

                scores.clear();
                for t_kv in kv_start..kv_end {
                    let k_vec = &k[t_kv * self.hidden_size + h_off
                        ..t_kv * self.hidden_size + h_off + self.head_dim];
                    let dot: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
                    scores.push(dot * self.scaling);
                }
                softmax_inplace(&mut scores);

                let dst = &mut attn_out[t_q * self.hidden_size + h_off
                    ..t_q * self.hidden_size + h_off + self.head_dim];
                for (offset, &prob) in scores.iter().enumerate() {
                    let t_kv = kv_start + offset;
                    let v_vec = &v[t_kv * self.hidden_size + h_off
                        ..t_kv * self.hidden_size + h_off + self.head_dim];
                    for (d_idx, &vv) in v_vec.iter().enumerate() {
                        dst[d_idx] += prob * vv;
                    }
                }
            }
        }

        self.o_proj.forward_2d(&attn_out, seq_len, self.hidden_size)
    }
}

struct EncoderLayer {
    hidden_size: usize,
    intermediate_size: usize,
    window: [usize; 2],
    input_gamma: Vec<f32>,
    post_gamma: Vec<f32>,
    self_attn: EncoderAttention,
    fc1: LinearLayer,
    fc2: LinearLayer,
}

impl EncoderLayer {
    fn load(
        tensors: &TensorMap,
        idx: usize,
        cfg: &MoonshineEncoderConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let prefix = format!("model.encoder.layers.{idx}");
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        Ok(Self {
            hidden_size: d,
            intermediate_size: inter,
            window: cfg.sliding_windows[idx],
            input_gamma: take_f32_vec(tensors, &format!("{prefix}.input_layernorm.gamma"), (d,))?,
            post_gamma: take_f32_vec(
                tensors,
                &format!("{prefix}.post_attention_layernorm.gamma"),
                (d,),
            )?,
            self_attn: EncoderAttention::load(tensors, &format!("{prefix}.self_attn"), cfg, quant)?,
            fc1: LinearLayer::load(tensors, &format!("{prefix}.mlp.fc1"), d, inter, true, quant)?,
            fc2: LinearLayer::load(tensors, &format!("{prefix}.mlp.fc2"), inter, d, true, quant)?,
        })
    }

    fn forward(&self, x: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let normed = layer_norm_rows(x, self.hidden_size, &self.input_gamma, 1.0, 1e-5);
        let attn = self.self_attn.forward(&normed, seq_len, self.window)?;
        let mut h: Vec<f32> = x.iter().zip(&attn).map(|(&a, &b)| a + b).collect();

        let post = layer_norm_rows(&h, self.hidden_size, &self.post_gamma, 1.0, 1e-5);
        let mut mlp = self.fc1.forward_2d(&post, seq_len, self.hidden_size)?;
        gelu_inplace(&mut mlp);
        let mlp_out = self.fc2.forward_2d(&mlp, seq_len, self.intermediate_size)?;

        for (dst, &val) in h.iter_mut().zip(&mlp_out) {
            *dst += val;
        }
        Ok(h)
    }
}

/// 6-layer sliding-window Moonshine Streaming encoder.
pub struct MoonshineEncoder {
    hidden_size: usize,
    layers: Vec<EncoderLayer>,
    final_gamma: Vec<f32>,
}

impl MoonshineEncoder {
    /// Load all encoder layers and final normalization weights.
    pub fn load(
        tensors: &TensorMap,
        cfg: &MoonshineEncoderConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            layers.push(EncoderLayer::load(tensors, idx, cfg, quant)?);
        }
        let final_gamma = take_f32_vec(
            tensors,
            "model.encoder.final_norm.gamma",
            (cfg.hidden_size,),
        )?;
        Ok(Self {
            hidden_size: cfg.hidden_size,
            layers,
            final_gamma,
        })
    }

    /// Encode `[seq_len, hidden_size]` frontend features into `[seq_len, hidden_size]`.
    pub fn forward(&self, features: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let mut h = features.to_vec();
        for layer in &self.layers {
            h = layer.forward(&h, seq_len)?;
        }
        Ok(layer_norm_rows(
            &h,
            self.hidden_size,
            &self.final_gamma,
            1.0,
            1e-5,
        ))
    }
}
