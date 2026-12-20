// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Moonshine Streaming 50 Hz audio frontend (CMVN, asinh compression, linear, 2x causal Conv1d).

use crate::error::Result;
use crate::stt::config::{MoonshineEncoderConfig, SttQuantMode};
use crate::stt::layers::{LinearLayer, TensorMap, dot_f32, silu_inplace, take_f32_vec};

/// Causal 1D convolution layer (`left_pad = kernel_size - 1`, `stride = 2`).
struct CausalConv1d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    /// Weight permuted at load time to `[out_channels, kernel_size, in_channels]` for contiguous `dot_f32`.
    weight_oki: Vec<f32>,
    bias: Vec<f32>, // [out_channels]
}

impl CausalConv1d {
    fn load(
        tensors: &TensorMap,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Result<Self> {
        let raw = take_f32_vec(
            tensors,
            &format!("{prefix}.weight"),
            (out_channels, in_channels, kernel_size),
        )?;
        let mut weight_oki = vec![0.0_f32; raw.len()];
        for oc in 0..out_channels {
            for ic in 0..in_channels {
                for k in 0..kernel_size {
                    let src = (oc * in_channels + ic) * kernel_size + k;
                    let dst = (oc * kernel_size + k) * in_channels + ic;
                    weight_oki[dst] = raw[src];
                }
            }
        }
        let bias = take_f32_vec(tensors, &format!("{prefix}.bias"), (out_channels,))?;
        Ok(Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            weight_oki,
            bias,
        })
    }

    /// Input `x` is `[seq_len, in_channels]` row-major; returns `[out_len, out_channels]` row-major.
    fn forward(&self, x: &[f32], seq_len: usize) -> (Vec<f32>, usize) {
        if seq_len == 0 {
            return (Vec::new(), 0);
        }
        let left_pad = self.kernel_size - 1;
        let padded_len = left_pad + seq_len;
        let out_len = (padded_len - self.kernel_size) / self.stride + 1;
        let mut out = vec![0.0_f32; out_len * self.out_channels];

        for t_out in 0..out_len {
            let t_start = t_out * self.stride;
            let dst_row = &mut out[t_out * self.out_channels..(t_out + 1) * self.out_channels];
            dst_row.copy_from_slice(&self.bias);

            for k in 0..self.kernel_size {
                let t_pad = t_start + k;
                if t_pad < left_pad {
                    continue;
                }
                let t_in = t_pad - left_pad;
                let src_row = &x[t_in * self.in_channels..(t_in + 1) * self.in_channels];

                for (oc, dst) in dst_row.iter_mut().enumerate().take(self.out_channels) {
                    let w_off = (oc * self.kernel_size + k) * self.in_channels;
                    let w_slice = &self.weight_oki[w_off..w_off + self.in_channels];
                    *dst += dot_f32(src_row, w_slice);
                }
            }
        }

        (out, out_len)
    }
}

/// Time-domain 50 Hz audio frontend for Moonshine Streaming.
pub struct AudioFrontend {
    frame_len: usize,
    hidden_size: usize,
    comp_scale: f32,
    linear: LinearLayer,
    conv1: CausalConv1d,
    conv2: CausalConv1d,
}

impl AudioFrontend {
    /// Load frontend weights from `tensors`.
    pub fn load(
        tensors: &TensorMap,
        cfg: &MoonshineEncoderConfig,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let frame_len =
            (f32::from(cfg.sample_rate as u16) * cfg.frame_ms / 1000.0).round() as usize;
        let log_k = take_f32_vec(tensors, "model.encoder.embedder.comp.log_k", ())
            .or_else(|_| take_f32_vec(tensors, "model.encoder.embedder.comp.log_k", (1,)))?;
        let comp_scale = log_k[0].exp();

        let linear = LinearLayer::load(
            tensors,
            "model.encoder.embedder.linear",
            frame_len,
            cfg.hidden_size,
            false,
            quant,
        )?;
        let conv1 = CausalConv1d::load(
            tensors,
            "model.encoder.embedder.conv1",
            cfg.hidden_size,
            cfg.hidden_size * 2,
            5,
            2,
        )?;
        let conv2 = CausalConv1d::load(
            tensors,
            "model.encoder.embedder.conv2",
            cfg.hidden_size * 2,
            cfg.hidden_size,
            5,
            2,
        )?;

        Ok(Self {
            frame_len,
            hidden_size: cfg.hidden_size,
            comp_scale,
            linear,
            conv1,
            conv2,
        })
    }

    /// Transform raw 16 kHz mono PCM into `[out_frames, hidden_size]` features.
    pub fn forward(&self, audio: &[f32]) -> Result<(Vec<f32>, usize)> {
        let num_frames = audio.len() / self.frame_len;
        if num_frames == 0 {
            return Ok((Vec::new(), 0));
        }

        let mut frames = Vec::with_capacity(num_frames * self.frame_len);
        for frame in audio[..num_frames * self.frame_len].chunks_exact(self.frame_len) {
            let mean = frame
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 })
                .sum::<f32>()
                / self.frame_len as f32;
            let var = frame
                .iter()
                .map(|&s| {
                    let clean = if s.is_finite() { s } else { 0.0 };
                    let d = clean - mean;
                    d * d
                })
                .sum::<f32>()
                / self.frame_len as f32;
            let inv_rms = 1.0 / (var + 1e-6).sqrt();
            for &s in frame {
                let clean = if s.is_finite() { s } else { 0.0 };
                let norm = (clean - mean) * inv_rms;
                frames.push((self.comp_scale * norm).asinh());
            }
        }

        let mut hidden = self
            .linear
            .forward_2d(&frames, num_frames, self.frame_len)?;
        silu_inplace(&mut hidden);

        let (mut c1, len1) = self.conv1.forward(&hidden, num_frames);
        silu_inplace(&mut c1);
        let (c2, len2) = self.conv2.forward(&c1, len1);
        let _ = self.hidden_size;
        Ok((c2, len2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_conv1d_downsamples_by_stride_two() {
        let conv = CausalConv1d {
            in_channels: 2,
            out_channels: 1,
            kernel_size: 5,
            stride: 2,
            weight_oki: vec![1.0; 10],
            bias: vec![0.0],
        };
        let input = vec![1.0_f32; 8 * 2];
        let (out, out_len) = conv.forward(&input, 8);
        assert_eq!(out_len, 4);
        assert_eq!(out.len(), 4);
        // First frame sees 1 valid input (2 channels * 1.0 = 2.0) + 4 left-pad zeros.
        assert!((out[0] - 2.0).abs() < 1e-5);
    }
}
