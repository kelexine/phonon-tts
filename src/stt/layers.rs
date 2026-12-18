// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Tensor loading, Q8_0 quantization, LayerNorm, activations, and attention primitives for Moonshine.

use std::collections::HashMap;

use xn::nn::Linear;
use xn::quantized::{GgmlDType, QLinear};
use xn::{CpuDevice, ModuleT, Shape, Tensor, TypedTensor};

use crate::error::{Error, Result};
use crate::stt::config::SttQuantMode;

/// Map of tensor names to loaded `xn` typed tensors.
pub type TensorMap = HashMap<String, TypedTensor<CpuDevice>>;

/// Linear layer supporting either F32 or `Q8_0` quantized weights.
pub enum LinearLayer {
    F32(Linear<f32, CpuDevice>),
    Q8(QLinear),
}

impl LinearLayer {
    /// Load a `Linear` weight (and optional bias) from `tensors`, quantizing if requested.
    pub fn load(
        tensors: &TensorMap,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        quant: SttQuantMode,
    ) -> Result<Self> {
        let w = take_f32_tensor(
            tensors,
            &format!("{prefix}.weight"),
            (out_features, in_features),
        )?;
        let mut linear = Linear::new(w);
        if has_bias {
            let b = take_f32_tensor(tensors, &format!("{prefix}.bias"), (out_features,))?;
            linear = linear.with_bias(b);
        }
        match quant {
            SttQuantMode::Q8 if in_features.is_multiple_of(32) => {
                let q = QLinear::from_linear(linear, GgmlDType::Q8_0).map_err(xn_err)?;
                Ok(Self::Q8(q))
            }
            SttQuantMode::Q8 | SttQuantMode::F32 => Ok(Self::F32(linear)),
        }
    }

    /// Forward pass for `[seq_len, in_features]` flattened row-major input -> `[seq_len, out_features]`.
    pub fn forward_2d(
        &self,
        input: &[f32],
        seq_len: usize,
        in_features: usize,
    ) -> Result<Vec<f32>> {
        let xs =
            Tensor::from_vec(input.to_vec(), (seq_len, in_features), &CpuDevice).map_err(xn_err)?;
        let out = match self {
            Self::F32(l) => l.forward(&xs).map_err(xn_err)?,
            Self::Q8(q) => q.forward(&xs).map_err(xn_err)?,
        };
        let data = out.to_vec().map_err(xn_err)?;
        Ok(data)
    }
}

/// Extract an `f32` `xn::Tensor` of an expected shape from the loaded safetensors map.
pub fn take_f32_tensor(
    tensors: &TensorMap,
    name: &str,
    expected_shape: impl Into<Shape>,
) -> Result<Tensor<f32, CpuDevice>> {
    let expected = expected_shape.into();
    let typed = tensors
        .get(name)
        .ok_or_else(|| Error::InvalidArgument(format!("missing tensor '{name}'")))?;
    let tensor = typed.to::<f32>().map_err(xn_err)?;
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

/// Apply LayerNorm over each row of length `dim` with optional `unit_offset` (`gamma + 1.0`).
pub fn layer_norm_rows(
    x: &[f32],
    dim: usize,
    gamma: &[f32],
    unit_offset: f32,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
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

/// Numerically stable in-place softmax over a slice.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
