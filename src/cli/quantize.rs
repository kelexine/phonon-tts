// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: CLI subcommand to quantize Moonshine Streaming safetensors into Q8_0 GGUF.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use phonon_tts::stt::quantize_moonshine_to_q8_gguf;

/// Arguments for `phonon-tts quantize-stt`.
#[derive(Debug, Args)]
pub struct QuantizeSttArgs {
    /// Input `model.safetensors` path.
    #[arg(
        long,
        default_value = "weights/moonshine-streaming-tiny/model.safetensors"
    )]
    pub input: PathBuf,

    /// Output `moonshine-streaming-tiny-Q8_0.gguf` path.
    #[arg(
        long,
        default_value = "weights/moonshine-streaming-tiny/moonshine-streaming-tiny-Q8_0.gguf"
    )]
    pub output: PathBuf,
}

/// Execute `phonon-tts quantize-stt`.
pub fn run(args: &QuantizeSttArgs) -> Result<()> {
    let summary = quantize_moonshine_to_q8_gguf(&args.input, &args.output)
        .with_context(|| format!("failed to quantize {}", args.input.display()))?;
    let mb = summary.output_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "wrote {} ({mb:.2} MB; {}/{} tensors quantized to Q8_0)",
        args.output.display(),
        summary.quantized_count,
        summary.tensor_count
    );
    Ok(())
}
