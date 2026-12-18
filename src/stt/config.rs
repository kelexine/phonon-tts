// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Configuration structs for Moonshine Streaming ASR models.

use std::path::PathBuf;

use clap::ValueEnum;
use serde::Deserialize;

/// Default local directory for `moonshine-ai/moonshine-streaming-tiny`.
pub const DEFAULT_STT_WEIGHTS_DIR: &str = "weights/moonshine-streaming-tiny";

/// Weight precision for Moonshine STT inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum SttQuantMode {
    /// 8-bit block quantization (`Q8_0` via `xn`) for ~3.7x smaller memory footprint.
    #[default]
    Q8,
    /// Full-precision 32-bit float from `model.safetensors`.
    F32,
}

/// Runtime configuration for loading [`crate::stt::SttEngine`].
#[derive(Clone, Debug)]
pub struct SttConfig {
    /// Directory containing `config.json`, `model.safetensors`, and `tokenizer.json`.
    pub model_dir: PathBuf,
    /// Linear weight precision.
    pub quant: SttQuantMode,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from(DEFAULT_STT_WEIGHTS_DIR),
            quant: SttQuantMode::Q8,
        }
    }
}

/// Parsed `config.json` from `moonshine-ai/moonshine-streaming-tiny`.
#[derive(Clone, Debug, Deserialize)]
pub struct MoonshineModelConfig {
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    pub rope_parameters: RopeConfig,
    pub encoder_config: MoonshineEncoderConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RopeConfig {
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct MoonshineEncoderConfig {
    pub frame_ms: f32,
    pub sample_rate: u32,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_windows: Vec<[usize; 2]>,
}
