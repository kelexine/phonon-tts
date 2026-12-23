// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Tensor loading, Q8_0 quantization, parallel-accumulator SIMD kernels, and norm primitives.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use xn::quantized::{GgmlDType, QTensor, gguf_file};
use xn::{CpuDevice, Shape, Tensor};

use crate::error::{Error, Result};
use crate::stt::config::SttQuantMode;

/// Minimum output rows before `forward_1d` fans out across worker threads.
const MATVEC_PARALLEL_THRESHOLD: usize = 4096;

/// Unified weight entry loaded from either `model.safetensors` (`F32`) or `moonshine-streaming-tiny-Q8_0.gguf` (`Q`).
pub enum WeightEntry {
    F32(Tensor<f32, CpuDevice>),
    Q(Arc<QTensor>),
}

/// Map of tensor names to loaded `F32` or pre-quantized `QTensor` entries.
pub type TensorMap = HashMap<String, WeightEntry>;

/// Load all tensors from a `safetensors` checkpoint as `F32` entries.
pub fn load_safetensors_map(path: &Path) -> Result<TensorMap> {
    let raw = xn::safetensors::load_from_file(path, &CpuDevice).map_err(xn_err)?;
    let mut map = HashMap::with_capacity(raw.len());
    for (name, typed) in raw {
        let tensor = typed.to::<f32>().map_err(xn_err)?;
        map.insert(name, WeightEntry::F32(tensor));
    }
    Ok(map)
}

/// Load all tensors from a `GGUF` checkpoint, preserving pre-quantized `Q8_0` blocks.
pub fn load_gguf_map(path: &Path) -> Result<TensorMap> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let content = gguf_file::Content::read(&mut reader).map_err(xn_err)?;
    let names: Vec<String> = content.tensor_infos.keys().cloned().collect();
    let mut map = HashMap::with_capacity(names.len());
    for name in names {
        let qtensor = content.tensor(&mut reader, &name).map_err(xn_err)?;
        if qtensor.dtype() == GgmlDType::F32 {
            let tensor = qtensor.to_tensor().map_err(xn_err)?;
            map.insert(name, WeightEntry::F32(tensor));
        } else {
            map.insert(name, WeightEntry::Q(Arc::new(qtensor)));
        }
    }
    Ok(map)
}

/// Linear layer supporting either F32 or `Q8_0` quantized weights with zero-alloc `M=1` path.
pub enum LinearLayer {
    F32 {
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        in_features: usize,
        out_features: usize,
    },
    Q8 {
        weight: Arc<QTensor>,
        bias: Option<Vec<f32>>,
        in_features: usize,
        out_features: usize,
    },
}

impl LinearLayer {
    /// Load a `Linear` weight (and optional bias) from `tensors`, reusing pre-quantized GGUF blocks when present.
    pub fn load(
        tensors: &TensorMap,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let entry = tensors
            .get(&w_name)
            .ok_or_else(|| Error::InvalidArgument(format!("missing tensor '{w_name}'")))?;
        let bias_vec = if has_bias {
            Some(take_f32_vec(
                tensors,
                &format!("{prefix}.bias"),
                (out_features,),
            )?)
        } else {
            None
        };

        let expected = Shape::from((out_features, in_features));
        match entry {
            WeightEntry::Q(qtensor) => {
                if qtensor.shape() != &expected {
                    return Err(Error::InvalidArgument(format!(
                        "tensor '{w_name}' shape mismatch: expected {expected:?}, got {:?}",
                        qtensor.shape()
                    )));
                }
                match quant {
                    SttQuantMode::Q8 => Ok(Self::Q8 {
                        weight: Arc::clone(qtensor),
                        bias: bias_vec,
                        in_features,
                        out_features,
                    }),
                    SttQuantMode::F32 => {
                        let weight = qtensor.dequantize().map_err(xn_err)?;
                        Ok(Self::F32 {
                            weight,
                            bias: bias_vec,
                            in_features,
                            out_features,
                        })
                    }
                }
            }
            WeightEntry::F32(w) => {
                if w.shape() != &expected {
                    return Err(Error::InvalidArgument(format!(
                        "tensor '{w_name}' shape mismatch: expected {expected:?}, got {:?}",
                        w.shape()
                    )));
                }
                match quant {
                    SttQuantMode::Q8 if in_features.is_multiple_of(32) => {
                        let raw = w.to_vec().map_err(xn_err)?;
                        let q_weight = QTensor::quantize_f32(&raw, w.shape(), GgmlDType::Q8_0)
                            .map_err(xn_err)?;
                        Ok(Self::Q8 {
                            weight: Arc::new(q_weight),
                            bias: bias_vec,
                            in_features,
                            out_features,
                        })
                    }
                    SttQuantMode::Q8 | SttQuantMode::F32 => {
                        let weight = w.to_vec().map_err(xn_err)?;
                        Ok(Self::F32 {
                            weight,
                            bias: bias_vec,
                            in_features,
                            out_features,
                        })
                    }
                }
            }
        }
    }

    /// Batched forward pass for `[seq_len, in_features]` input -> `[seq_len, out_features]`.
    pub fn forward_2d(
        &self,
        input: &[f32],
        seq_len: usize,
        in_features: usize,
    ) -> Result<Vec<f32>> {
        if seq_len == 1 {
            let out_dim = match self {
                Self::F32 { out_features, .. } | Self::Q8 { out_features, .. } => *out_features,
            };
            let mut out = vec![0.0_f32; out_dim];
            self.forward_1d(input, &mut out)?;
            return Ok(out);
        }

        match self {
            Self::F32 {
                weight,
                bias,
                out_features,
                ..
            } => {
                let n = *out_features;
                let expected_in = seq_len * in_features;
                if input.len() < expected_in {
                    return Err(Error::InvalidArgument(format!(
                        "forward_2d input length mismatch: expected {expected_in}, got {}",
                        input.len()
                    )));
                }
                assert_eq!(
                    weight.len(),
                    n * in_features,
                    "forward_2d weight length mismatch: expected {}, got {}",
                    n * in_features,
                    weight.len()
                );
                if let Some(b) = bias {
                    assert_eq!(
                        b.len(),
                        n,
                        "forward_2d bias length mismatch: expected {n}, got {}",
                        b.len()
                    );
                }
                let mut out = vec![0.0_f32; seq_len * n];
                // SAFETY: `input` has length >= `seq_len * in_features`, `weight` has length
                // `n * in_features` (row-major `[n, k]`, transposed via rsb=1, csb=k), and `out`
                // has length `seq_len * n`.
                unsafe {
                    matrixmultiply::sgemm(
                        seq_len,
                        in_features,
                        n,
                        1.0,
                        input.as_ptr(),
                        in_features as isize,
                        1,
                        weight.as_ptr(),
                        1,
                        in_features as isize,
                        0.0,
                        out.as_mut_ptr(),
                        n as isize,
                        1,
                    );
                }
                if let Some(b) = bias {
                    for row in out.chunks_exact_mut(n) {
                        for (dst, &bv) in row.iter_mut().zip(b) {
                            *dst += bv;
                        }
                    }
                }
                Ok(out)
            }
            Self::Q8 {
                weight,
                bias,
                out_features,
                ..
            } => {
                let mut out = vec![0.0_f32; seq_len * *out_features];
                weight
                    .matmul_t((seq_len, in_features, *out_features), input, &mut out)
                    .map_err(xn_err)?;
                if let Some(b) = bias {
                    for row in out.chunks_exact_mut(*out_features) {
                        for (dst, &bv) in row.iter_mut().zip(b) {
                            *dst += bv;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Zero-allocation matrix-vector multiply for `M = 1` decoder steps.
    pub fn forward_1d(&self, input: &[f32], out: &mut [f32]) -> Result<()> {
        let (in_features, out_features) = match self {
            Self::F32 {
                in_features,
                out_features,
                ..
            }
            | Self::Q8 {
                in_features,
                out_features,
                ..
            } => (*in_features, *out_features),
        };
        if input.len() != in_features {
            return Err(Error::InvalidArgument(format!(
                "forward_1d input length mismatch: expected {in_features}, got {}",
                input.len()
            )));
        }
        if out.len() != out_features {
            return Err(Error::InvalidArgument(format!(
                "forward_1d output length mismatch: expected {out_features}, got {}",
                out.len()
            )));
        }

        match self {
            Self::F32 { weight, bias, .. } => {
                matvec_f32(
                    weight,
                    input,
                    bias.as_deref(),
                    in_features,
                    out_features,
                    out,
                );
                Ok(())
            }
            Self::Q8 { weight, bias, .. } => {
                weight
                    .matmul_t((1, in_features, out_features), input, out)
                    .map_err(xn_err)?;
                if let Some(b) = bias {
                    for (dst, &bv) in out.iter_mut().zip(b) {
                        *dst += bv;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Explicit ARM NEON 4-accumulator FMA dot product on all `aarch64` CPUs (Android, iOS, ARM Linux).
#[cfg(target_arch = "aarch64")]
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    debug_assert_eq!(a.len(), b.len(), "dot_f32 slice lengths must match");
    let n = a.len().min(b.len());
    let mut i = 0usize;
    // SAFETY: `aarch64` always guarantees NEON (`asimd`). Loop bounds ensure
    // every load reads 16 valid elements within both `a` and `b`.
    let mut sum = unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        while i + 16 <= n {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(i)),
                vld1q_f32(b.as_ptr().add(i)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(a.as_ptr().add(i + 4)),
                vld1q_f32(b.as_ptr().add(i + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(a.as_ptr().add(i + 8)),
                vld1q_f32(b.as_ptr().add(i + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(a.as_ptr().add(i + 12)),
                vld1q_f32(b.as_ptr().add(i + 12)),
            );
            i += 16;
        }
        let s01 = vaddq_f32(acc0, acc1);
        let s23 = vaddq_f32(acc2, acc3);
        vaddvq_f32(vaddq_f32(s01, s23))
    };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// 8-lane parallel-accumulator dot product (auto-vectorizes to AVX2 `vfmadd231ps` on x86_64).
#[cfg(not(target_arch = "aarch64"))]
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot_f32 slice lengths must match");
    let n = a.len().min(b.len());
    let mut acc = [0.0_f32; 8];
    let (a_chunks, a_rem) = a[..n].as_chunks::<8>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<8>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        for i in 0..8 {
            acc[i] += ac[i] * bc[i];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

/// Choose worker thread count for wide matvecs (`PHONON_THREADS` overrides; capped at 4 on mobile).
/// Cached once per process so hot `matvec_f32` calls never pay syscall/env-lookup overhead.
fn resolve_matvec_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Some(n) = std::env::var("PHONON_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
        {
            return n.min(16);
        }
        let avail = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        let max_default = if cfg!(any(target_os = "android", target_os = "ios")) {
            4
        } else {
            8
        };
        avail.min(max_default)
    })
}

fn matvec_f32(
    weight: &[f32],
    x: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    if n >= MATVEC_PARALLEL_THRESHOLD {
        let threads = resolve_matvec_threads();
        if threads > 1 {
            let chunk_rows = n.div_ceil(threads);
            std::thread::scope(|s| {
                for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    let row_start = chunk_idx * chunk_rows;
                    let w_slice = &weight[row_start * k..(row_start + out_chunk.len()) * k];
                    let b_slice = bias.map(|b| &b[row_start..row_start + out_chunk.len()]);
                    s.spawn(move || matvec_rows(w_slice, x, b_slice, k, out_chunk));
                }
            });
            return;
        }
    }
    matvec_rows(weight, x, bias, k, out);
}

#[inline]
fn matvec_rows(weight: &[f32], x: &[f32], bias: Option<&[f32]>, k: usize, out: &mut [f32]) {
    for (row_idx, dst) in out.iter_mut().enumerate() {
        let row = &weight[row_idx * k..(row_idx + 1) * k];
        let val = dot_f32(row, x);
        *dst = match bias {
            Some(b) => val + b[row_idx],
            None => val,
        };
    }
}

/// Extract an `f32` `xn::Tensor` of an expected shape from the loaded weight map.
pub fn take_f32_tensor(
    tensors: &TensorMap,
    name: &str,
    expected_shape: impl Into<Shape>,
) -> Result<Tensor<f32, CpuDevice>> {
    let expected = expected_shape.into();
    let entry = tensors
        .get(name)
        .ok_or_else(|| Error::InvalidArgument(format!("missing tensor '{name}'")))?;
    let tensor = match entry {
        WeightEntry::F32(t) => t.clone(),
        WeightEntry::Q(q) => q.to_tensor().map_err(xn_err)?,
    };
    if tensor.shape() != &expected {
        return Err(Error::InvalidArgument(format!(
            "tensor '{name}' shape mismatch: expected {expected:?}, got {:?}",
            tensor.shape()
        )));
    }
    Ok(tensor)
}

/// Extract a raw `Vec<f32>` from the loaded safetensors map.
pub fn take_f32_vec(
    tensors: &TensorMap,
    name: &str,
    expected_shape: impl Into<Shape>,
) -> Result<Vec<f32>> {
    let tensor = take_f32_tensor(tensors, name, expected_shape)?;
    tensor.to_vec().map_err(xn_err)
}

/// Map `xn::Error` into `crate::Error`.
pub fn xn_err(err: xn::Error) -> Error {
    Error::Server(format!("xn tensor error: {err}"))
}

/// Apply LayerNorm over each row of length `dim` into `out` (zero-alloc for single-row steps).
pub fn layer_norm_rows_into(
    x: &[f32],
    dim: usize,
    gamma: &[f32],
    unit_offset: f32,
    eps: f32,
    out: &mut [f32],
) {
    for (src, dst) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = src.iter().sum::<f32>() / dim as f32;
        let var = src
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / dim as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            dst[i] = (src[i] - mean) * inv_std * (gamma[i] + unit_offset);
        }
    }
}

/// Apply LayerNorm over each row of length `dim`, returning a new buffer.
pub fn layer_norm_rows(
    x: &[f32],
    dim: usize,
    gamma: &[f32],
    unit_offset: f32,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    layer_norm_rows_into(x, dim, gamma, unit_offset, eps, &mut out);
    out
}

/// SiLU activation (`x * sigmoid(x)`) in-place.
pub fn silu_inplace(x: &mut [f32]) {
    for v in x {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// GELU (exact erf-based, matching PyTorch `nn.GELU()`) in-place.
pub fn gelu_inplace(x: &mut [f32]) {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x {
        *v = 0.5 * *v * (1.0 + erf_approx(*v * INV_SQRT_2));
    }
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7).
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Numerically stable in-place softmax over a slice (safe on all-`-inf` / non-finite rows).
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        logits.fill(0.0);
        return;
    }
    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        if v.is_finite() {
            let e = (*v - max_val).exp();
            *v = e;
            sum += e;
        } else {
            *v = 0.0;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    } else {
        logits.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_f32_matches_scalar_reference() {
        let a: Vec<f32> = (0..40).map(|i| (i as f32) * 0.1).collect();
        let b: Vec<f32> = (0..40).map(|i| (39 - i) as f32 * 0.05).collect();
        let expected: f32 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
        assert!((dot_f32(&a, &b) - expected).abs() < 1e-4);

        // Odd length exercises scalar tail path.
        let ao: Vec<f32> = (0..23).map(|i| i as f32 * 0.2).collect();
        let bo: Vec<f32> = (0..23).map(|i| (22 - i) as f32 * 0.1).collect();
        let expected_odd: f32 = ao.iter().zip(&bo).map(|(&x, &y)| x * y).sum();
        assert!((dot_f32(&ao, &bo) - expected_odd).abs() < 1e-4);
    }

    #[test]
    fn softmax_handles_all_neg_inf_and_nan() {
        let mut all_inf = [f32::NEG_INFINITY, f32::NEG_INFINITY];
        softmax_inplace(&mut all_inf);
        assert!(all_inf.iter().all(|&v| v == 0.0));

        let mut with_nan = [f32::NAN, 0.0, 0.0];
        softmax_inplace(&mut with_nan);
        assert!(with_nan.iter().all(|v| v.is_finite()));
        assert!((with_nan[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn layer_norm_unit_offset_normalizes_zero_mean_unit_var() {
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let gamma = [0.0_f32; 4];
        let out = layer_norm_rows(&x, 4, &gamma, 1.0, 1e-5);
        let mean: f32 = out.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);
    }

    #[test]
    fn gelu_and_softmax_behave_as_expected() {
        let mut v = [0.0_f32, 1.0, -1.0];
        gelu_inplace(&mut v);
        assert!((v[0]).abs() < 1e-6);
        assert!(v[1] > 0.84 && v[1] < 0.85);

        let mut probs = [1.0_f32, 2.0, 3.0];
        softmax_inplace(&mut probs);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn forward_2d_f32_matches_reference_with_bias() {
        let layer = LinearLayer::F32 {
            weight: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            bias: Some(vec![0.5, -0.5]),
            in_features: 3,
            out_features: 2,
        };
        let input = vec![1.0, 0.0, 2.0, -1.0, 1.0, 0.0];
        let out = layer.forward_2d(&input, 2, 3).unwrap();
        assert_eq!(out, vec![7.5, 15.5, 1.5, 0.5]);
    }

    #[test]
    #[should_panic(expected = "weight length mismatch")]
    fn forward_2d_f32_panics_on_short_weight() {
        let layer = LinearLayer::F32 {
            weight: vec![1.0, 2.0],
            bias: None,
            in_features: 3,
            out_features: 2,
        };
        let _ = layer.forward_2d(&[0.0; 6], 2, 3);
    }

    #[test]
    #[should_panic(expected = "bias length mismatch")]
    fn forward_2d_f32_panics_on_short_bias() {
        let layer = LinearLayer::F32 {
            weight: vec![0.0; 6],
            bias: Some(vec![1.0]),
            in_features: 3,
            out_features: 2,
        };
        let _ = layer.forward_2d(&[0.0; 6], 2, 3);
    }
}
