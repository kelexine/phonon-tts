// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Thread-safe SttEngine wrapping Moonshine frontend, encoder, decoder, and HF tokenizer.

use std::fs;
use std::sync::Arc;

use tokenizers::Tokenizer;

use crate::capture::split::{SPLIT_RMS_WINDOW_MS, SPLIT_SEARCH_HALF_SECS, find_quietest_point};
use crate::error::{Error, Result};
use crate::stt::config::{MoonshineModelConfig, SttConfig, SttQuantMode};
use crate::stt::decoder::MoonshineDecoder;
use crate::stt::encoder::MoonshineEncoder;
use crate::stt::frontend::AudioFrontend;
use crate::stt::layers::{load_gguf_map, load_safetensors_map};
use crate::stt::timing::{StageTimings, timed};

struct MoonshineInner {
    sample_rate: u32,
    frontend: AudioFrontend,
    encoder: MoonshineEncoder,
    decoder: MoonshineDecoder,
    tokenizer: Tokenizer,
}

/// Maximum audio chunk length in seconds per decoder pass (well under `max_pos` 81.92s).
const MAX_CHUNK_SECS: usize = 20;

/// Thread-safe handle to a loaded Moonshine Streaming ASR model.
#[derive(Clone)]
pub struct SttEngine {
    inner: Arc<MoonshineInner>,
}

/// Preferred pre-quantized GGUF filename (uses Hugging Face `Q8_0` auto-detection tag).
const STT_GGUF_NAME: &str = "moonshine-streaming-tiny-Q8_0.gguf";

/// Legacy pre-quantized GGUF filename kept as a read fallback for existing local installs.
const LEGACY_STT_GGUF_NAME: &str = "model.q8.gguf";

impl SttEngine {
    /// Load `config.json`, `moonshine-streaming-tiny-Q8_0.gguf` (preferred for `Q8`, falling back
    /// to legacy `model.q8.gguf`) or `model.safetensors`, and `tokenizer.json`.
    pub fn load(cfg: &SttConfig) -> Result<Self> {
        let started = std::time::Instant::now();
        let config_path = cfg.model_dir.join("config.json");
        let gguf_path = {
            let preferred = cfg.model_dir.join(STT_GGUF_NAME);
            if preferred.exists() {
                preferred
            } else {
                cfg.model_dir.join(LEGACY_STT_GGUF_NAME)
            }
        };
        let safetensors_path = cfg.model_dir.join("model.safetensors");
        let tokenizer_path = cfg.model_dir.join("tokenizer.json");

        let config_raw = fs::read_to_string(&config_path)?;
        let model_cfg: MoonshineModelConfig = serde_json::from_str(&config_raw)
            .map_err(|e| Error::InvalidArgument(format!("invalid moonshine config.json: {e}")))?;

        let tensors = if cfg.quant == SttQuantMode::Q8 && gguf_path.exists() {
            tracing::info!(path = %gguf_path.display(), "loading pre-quantized Moonshine Q8_0 GGUF");
            load_gguf_map(&gguf_path)?
        } else if safetensors_path.exists() {
            load_safetensors_map(&safetensors_path)?
        } else if gguf_path.exists() {
            tracing::info!(path = %gguf_path.display(), "loading Moonshine GGUF");
            load_gguf_map(&gguf_path)?
        } else {
            return Err(Error::InvalidArgument(format!(
                "no {STT_GGUF_NAME}, {LEGACY_STT_GGUF_NAME}, or model.safetensors found in {}",
                cfg.model_dir.display()
            )));
        };
        let frontend = AudioFrontend::load(&tensors, &model_cfg.encoder_config, cfg.quant)?;
        let encoder = MoonshineEncoder::load(&tensors, &model_cfg.encoder_config, cfg.quant)?;
        let decoder = MoonshineDecoder::load(&tensors, &model_cfg, cfg.quant)?;

        let weights_ms = started.elapsed().as_millis() as u64;
        let (tokenizer, tokenizer_time) = timed(|| Tokenizer::from_file(&tokenizer_path));
        let tokenizer = tokenizer
            .map_err(|e| Error::InvalidArgument(format!("failed to load tokenizer.json: {e}")))?;
        let tokenizer_ms = tokenizer_time.as_millis() as u64;
        tracing::debug!(weights_ms, tokenizer_ms, "stt load timings");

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

    /// Transcribe 16 kHz mono `f32` PCM samples into text, chunking long audio automatically.
    pub fn transcribe_pcm_16k(&self, samples: &[f32]) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }
        let chunks = split_audio_chunks(samples, self.inner.sample_rate);
        let mut parts = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let text = self.transcribe_chunk(chunk)?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
        Ok(parts.join(" "))
    }

    fn transcribe_chunk(&self, samples: &[f32]) -> Result<String> {
        let mut timings = StageTimings::default();
        let (frontend_out, elapsed) = timed(|| self.inner.frontend.forward(samples));
        timings.frontend = elapsed;
        let (features, enc_len) = frontend_out?;
        if enc_len == 0 {
            return Ok(String::new());
        }
        let (enc_out, elapsed) = timed(|| self.inner.encoder.forward(&features, enc_len));
        timings.encoder = elapsed;
        let enc_hidden = enc_out?;
        let secs = samples.len() as f32 / self.inner.sample_rate as f32;
        let max_tokens = ((secs * 6.5).ceil() as usize).max(8);

        let (decoded, elapsed) = timed(|| {
            self.inner
                .decoder
                .decode_greedy(&enc_hidden, enc_len, max_tokens)
        });
        timings.decoder = elapsed;
        let token_ids = decoded?;
        timings.log(secs, token_ids.len());
        let text = self
            .inner
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| Error::Server(format!("tokenizer decode failed: {e}")))?;
        Ok(text.trim().to_string())
    }
}

/// Split long audio into ~20s slices at the quietest 50 ms frame within `±2s` of each boundary.
fn split_audio_chunks(samples: &[f32], sample_rate: u32) -> Vec<&[f32]> {
    let sr = sample_rate as usize;
    let max_chunk = sr * MAX_CHUNK_SECS;
    if samples.len() <= max_chunk {
        return vec![samples];
    }

    let half_search = sr * SPLIT_SEARCH_HALF_SECS;
    let rms_win = (sr * SPLIT_RMS_WINDOW_MS / 1000).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < samples.len() {
        let remaining = samples.len() - start;
        if remaining <= max_chunk {
            chunks.push(&samples[start..]);
            break;
        }
        let target = start + max_chunk;
        let lo = target.saturating_sub(half_search).max(start + rms_win);
        let hi = (target + half_search)
            .min(samples.len())
            .saturating_sub(rms_win);
        let split_at = find_quietest_point(samples, lo, hi, rms_win).unwrap_or(target);
        chunks.push(&samples[start..split_at]);
        start = split_at;
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_audio_stays_single_chunk() {
        let pcm = vec![0.1_f32; 16_000 * 10];
        let chunks = split_audio_chunks(&pcm, 16_000);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), pcm.len());
    }

    #[test]
    fn long_audio_splits_at_quiet_boundary() {
        let sr = 16_000usize;
        let mut pcm = vec![0.5_f32; sr * 45];
        // Carve a silent valley right at 19.0s..19.2s.
        let silent_start = sr * 19;
        let silent_end = silent_start + sr / 5;
        pcm[silent_start..silent_end].fill(0.0);

        let chunks = split_audio_chunks(&pcm, sr as u32);
        assert!(chunks.len() >= 2);
        let first_len = chunks[0].len();
        assert!(first_len >= silent_start && first_len <= silent_end);
    }
}
