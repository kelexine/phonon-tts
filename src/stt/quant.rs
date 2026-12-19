// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Quantize Moonshine Streaming safetensors weights into a compact Q8_0 GGUF file.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use xn::quantized::{GgmlDType, QStorage, QTensor, gguf_file};
use xn::{CpuDevice, Shape, safetensors};

use crate::error::{Error, Result};
use crate::stt::layers::xn_err;

/// Weight suffixes corresponding to 2D `Linear` projections quantized to `Q8_0` when `last_dim % 32 == 0`.
const QUANT_SUFFIXES: &[&str] = &[
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "fc1.weight",
    "fc2.weight",
    "proj_out.weight",
];

/// Summary returned after writing a quantized Moonshine GGUF file.
#[derive(Clone, Debug)]
pub struct QuantizeSummary {
    /// Total tensors written into the GGUF file.
    pub tensor_count: usize,
    /// Number of tensors quantized to `Q8_0`.
    pub quantized_count: usize,
    /// Output GGUF size in bytes.
    pub output_bytes: u64,
}

/// Read `model.safetensors` from `input_dir` and write `output_file` as a `Q8_0` GGUF.
pub fn quantize_moonshine_to_q8_gguf(
    input_safetensors: &Path,
    output_gguf: &Path,
) -> Result<QuantizeSummary> {
    let tensors = safetensors::load_from_file(input_safetensors, &CpuDevice).map_err(xn_err)?;
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();

    let mut qtensors = Vec::with_capacity(names.len());
    let mut quantized_count = 0usize;

    for name in names {
        let typed = &tensors[name];
        let shape = typed.shape().clone();
        let data = typed
            .to::<f32>()
            .map_err(xn_err)?
            .to_vec()
            .map_err(xn_err)?;

        let qtensor = if should_quantize(name, shape.dims()) {
            quantized_count += 1;
            QTensor::quantize_f32(&data, &shape, GgmlDType::Q8_0).map_err(xn_err)?
        } else {
            // GGUF cannot store 0-D scalar tensors (e.g. `comp.log_k`); promote `[]` -> `[1]`.
            let store_shape = if shape.dims().is_empty() {
                Shape::from((1,))
            } else {
                shape
            };
            QTensor::new(QStorage::Cpu(Box::new(data)), store_shape).map_err(xn_err)?
        };
        qtensors.push((name.clone(), qtensor));
    }

    if let Some(parent) = output_gguf.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let file = File::create(output_gguf)?;
    let mut writer = BufWriter::new(file);
    gguf_file::write(&mut writer, &[], &refs).map_err(xn_err)?;
    drop(writer);

    let output_bytes = std::fs::metadata(output_gguf)?.len();
    Ok(QuantizeSummary {
        tensor_count: qtensors.len(),
        quantized_count,
        output_bytes,
    })
}

fn should_quantize(name: &str, dims: &[usize]) -> bool {
    if dims.len() != 2 {
        return false;
    }
    let last_dim = dims[1];
    if !last_dim.is_multiple_of(32) {
        return false;
    }
    QUANT_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
}

/// Ensure a GGUF file exists at `path` and can be opened cleanly.
pub fn validate_gguf_header(path: &Path) -> Result<usize> {
    let mut file = File::open(path)?;
    let content = gguf_file::Content::read(&mut file)
        .map_err(|e| Error::InvalidArgument(format!("invalid GGUF {}: {e}", path.display())))?;
    Ok(content.tensor_infos.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizes_only_eligible_2d_linear_weights() {
        assert!(should_quantize(
            "model.decoder.layers.0.self_attn.q_proj.weight",
            &[320, 320]
        ));
        assert!(should_quantize("proj_out.weight", &[32768, 320]));
        assert!(!should_quantize(
            "model.encoder.embedder.linear.weight",
            &[320, 80]
        ));
        assert!(!should_quantize(
            "model.encoder.embedder.conv1.weight",
            &[640, 320, 5]
        ));
        assert!(!should_quantize(
            "model.decoder.layers.0.mlp.fc1.bias",
            &[2560]
        ));
    }
}
