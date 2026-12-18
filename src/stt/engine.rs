// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Thread-safe SttEngine wrapping Moonshine frontend, encoder, decoder, and HF tokenizer.

use std::fs;
use std::sync::Arc;

use tokenizers::Tokenizer;
use xn::CpuDevice;

use crate::error::{Error, Result};
use crate::stt::config::{MoonshineModelConfig, SttConfig};
use crate::stt::decoder::MoonshineDecoder;
use crate::stt::encoder::MoonshineEncoder;
use crate::stt::frontend::AudioFrontend;
use crate::stt::layers::xn_err;

struct MoonshineInner {
    sample_rate: u32,
    frontend: AudioFrontend,
    encoder: MoonshineEncoder,
    decoder: MoonshineDecoder,
    tokenizer: Tokenizer,
}

/// Thread-safe handle to a loaded Moonshine Streaming ASR model.
#[derive(Clone)]
pub struct SttEngine {
    inner: Arc<MoonshineInner>,
}

impl SttEngine {
    /// Load `config.json`, `model.safetensors`, and `tokenizer.json` from `cfg.model_dir`.
    pub fn load(cfg: &SttConfig) -> Result<Self> {
        let config_path = cfg.model_dir.join("config.json");
        let weights_path = cfg.model_dir.join("model.safetensors");
        let tokenizer_path = cfg.model_dir.join("tokenizer.json");

        let config_raw = fs::read_to_string(&config_path)?;
        let model_cfg: MoonshineModelConfig = serde_json::from_str(&config_raw)
            .map_err(|e| Error::InvalidArgument(format!("invalid moonshine config.json: {e}")))?;

        let tensors = xn::safetensors::load_from_file(&weights_path, &CpuDevice).map_err(xn_err)?;
        let frontend = AudioFrontend::load(&tensors, &model_cfg.encoder_config, cfg.quant)?;
        let encoder = MoonshineEncoder::load(&tensors, &model_cfg.encoder_config, cfg.quant)?;
        let decoder = MoonshineDecoder::load(&tensors, &model_cfg, cfg.quant)?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::InvalidArgument(format!("failed to load tokenizer.json: {e}")))?;

        Ok(Self {
            inner: Arc::new(MoonshineInner {
                sample_rate: model_cfg.encoder_config.sample_rate,
                frontend,
                encoder,
                decoder,
                tokenizer,
            }),
        })
    }

    /// Expected input audio sample rate (16,000 Hz).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate
    }

    /// Transcribe 16 kHz mono `f32` PCM samples into text.
    pub fn transcribe_pcm_16k(&self, samples: &[f32]) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }
        let (features, enc_len) = self.inner.frontend.forward(samples)?;
        if enc_len == 0 {
            return Ok(String::new());
        }
        let enc_hidden = self.inner.encoder.forward(&features, enc_len)?;
        let secs = samples.len() as f32 / self.inner.sample_rate as f32;
        let max_tokens = ((secs * 6.5).ceil() as usize).max(8);

        let token_ids = self
            .inner
            .decoder
            .decode_greedy(&enc_hidden, enc_len, max_tokens)?;
        let text = self
            .inner
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| Error::Server(format!("tokenizer decode failed: {e}")))?;
        Ok(text.trim().to_string())
    }
}
