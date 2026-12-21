// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Moonshine Streaming 50 Hz audio frontend (CMVN, asinh compression, linear, 2x causal Conv1d).

use crate::error::Result;
use crate::stt::config::{MoonshineEncoderConfig, SttQuantMode};
use crate::stt::layers::{LinearLayer, TensorMap, silu_inplace, take_f32_vec};

/// Output rows convolved per GEMM call.
const CONV_BLOCK_ROWS: usize = 256;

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

        // Unfold the causal windows into a matrix and run one blocked SIMD GEMM
        // per block of rows; blocking bounds the scratch buffer on long audio.
        let row_len = self.kernel_size * self.in_channels;
        let mut windows = vec![0.0_f32; CONV_BLOCK_ROWS.min(out_len) * row_len];
        for (block, dst) in out
            .chunks_mut(CONV_BLOCK_ROWS * self.out_channels)
            .enumerate()
        {
            let rows = dst.len() / self.out_channels;
            let windows = &mut windows[..rows * row_len];
            for (r, window) in windows.chunks_exact_mut(row_len).enumerate() {
                let t_start = (block * CONV_BLOCK_ROWS + r) * self.stride;
                for (k, slot) in window.chunks_exact_mut(self.in_channels).enumerate() {
                    match (t_start + k).checked_sub(left_pad) {
                        Some(t_in) => slot.copy_from_slice(
                            &x[t_in * self.in_channels..(t_in + 1) * self.in_channels],
                        ),
                        None => slot.fill(0.0),
                    }
                }
            }
            for row in dst.chunks_exact_mut(self.out_channels) {
                row.copy_from_slice(&self.bias);
            }
            assert_eq!(self.weight_oki.len(), self.out_channels * row_len);
            // SAFETY: `windows` is `rows x row_len` row-major, `weight_oki` is
            // `out_channels x row_len` (read transposed through its strides) and
            // `dst` is `rows x out_channels`; all lengths are checked above and
            // `dst` does not alias either input.
            unsafe {
                matrixmultiply::sgemm(
                    rows,
                    row_len,
                    self.out_channels,
                    1.0,
                    windows.as_ptr(),
                    row_len as isize,
                    1,
                    self.weight_oki.as_ptr(),
                    1,
                    row_len as isize,
                    1.0,
                    dst.as_mut_ptr(),
                    self.out_channels as isize,
                    1,
                );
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

    /// The GEMM path must match a direct convolution, including across block edges.
    #[test]
    fn causal_conv1d_matches_direct_convolution() {
        let (ic, oc, ks, stride) = (7, 5, 5, 2);
        let wave = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 50.0;
        let conv = CausalConv1d {
            in_channels: ic,
            out_channels: oc,
            kernel_size: ks,
            stride,
            weight_oki: (0..oc * ks * ic).map(wave).collect(),
            bias: (0..oc).map(wave).collect(),
        };
        for seq_len in [1, 2, 5, 511, 512, 513, 1201] {
            let x: Vec<f32> = (0..seq_len * ic).map(|i| wave(i + 3)).collect();
            let (out, out_len) = conv.forward(&x, seq_len);
            assert_eq!(out_len, (seq_len - 1) / stride + 1);
            for t in 0..out_len {
                for o in 0..oc {
                    let mut want = conv.bias[o];
                    for k in 0..ks {
                        if let Some(t_in) = (t * stride + k).checked_sub(ks - 1) {
                            for c in 0..ic {
                                want += x[t_in * ic + c] * conv.weight_oki[(o * ks + k) * ic + c];
                            }
                        }
                    }
                    let got = out[t * oc + o];
                    assert!((got - want).abs() < 1e-3, "len {seq_len} t {t} o {o}");
                }
            }
        }
    }
}
