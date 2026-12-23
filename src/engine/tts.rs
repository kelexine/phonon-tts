// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Pure-Rust wrapper around ptts::Synth with voice alias registration and PCM/WAV helpers.

use std::sync::Arc;

use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::synth::{SpeechOptions, SpeechStream, Synth};

use crate::config::{BUILTIN_VOICES, EngineConfig, resolve_voice_name};
use crate::engine::pronounce::rewrite_for_speech;
use crate::error::{Error, Result};

/// Parameters for a single text-to-speech synthesis request.
#[derive(Clone, Debug)]
pub struct SynthesisRequest {
    /// Input text to speak.
    pub text: String,
    /// Optional voice name or checkpoint ID.
    pub voice: Option<String>,
    /// Optional sampling temperature override.
    pub temperature: Option<f32>,
    /// Optional deterministic seed.
    pub seed: Option<u64>,
}

impl SynthesisRequest {
    /// Create a synthesis request with default options.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            temperature: None,
            seed: None,
        }
    }

    /// Set the target voice name or ID.
    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    fn to_speech_options(&self) -> SpeechOptions {
        let mut opts = SpeechOptions::default();
        if let Some(voice) = &self.voice {
            opts.voice = Some(resolve_voice_name(voice));
        }
        if let Some(temp) = self.temperature {
            opts.temperature = Some(temp);
        }
        if let Some(seed) = self.seed {
            opts.seed = Some(seed);
        }
        opts
    }
}

/// Thread-safe handle to a loaded Phonon TTS model.
#[derive(Clone)]
pub struct TtsEngine {
    synth: Arc<Synth>,
    sample_rate: u32,
    model_id: String,
}

impl TtsEngine {
    /// Load a Phonon checkpoint from a local directory (or `hf://` source if `hub` is enabled).
    pub fn load(config: &EngineConfig) -> Result<Self> {
        let source = config.model_source.to_string_lossy();
        let options = ResolveOptions {
            quant: config.quant.into(),
            weights: None,
        };
        let checkpoint = Checkpoint::locate(&source, options)?;

        let mut builder = checkpoint.builder(config.lang).device(config.device);
        let closed_voices = checkpoint.config.closed_voices();
        if !closed_voices {
            for (name, path) in &checkpoint.voices {
                builder = builder.add_voice(name, path);
            }
        }

        if let Some(voice) = &config.default_voice {
            builder = builder.voice(resolve_voice_name(voice));
        } else if closed_voices {
            builder = builder.voice(resolve_voice_name(crate::config::DEFAULT_VOICE));
        }

        let mut synth = builder.build()?;
        register_builtin_aliases(&mut synth);

        let model_id = infer_model_id(&config.model_source);
        let sample_rate = synth.sample_rate();
        Ok(Self {
            synth: Arc::new(synth),
            sample_rate,
            model_id,
        })
    }

    /// Loaded model identifier derived from `model_source`.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Output sample rate in Hz (24,000 Hz for Phonon English checkpoints).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// All registered voice names and aliases, sorted.
    #[must_use]
    pub fn voices(&self) -> Vec<String> {
        self.synth.voices()
    }

    /// Synthesize the full utterance into mono `f32` PCM samples in `[-1.0, 1.0]`.
    pub fn synthesize(&self, req: &SynthesisRequest) -> Result<Vec<f32>> {
        validate_text(&req.text)?;
        let text = rewrite_for_speech(&req.text);
        let pcm = self.synth.say_with(&text, &req.to_speech_options())?;
        Ok(pcm)
    }

    /// Stream mono `f32` PCM chunks as they are generated.
    pub fn stream(&self, req: &SynthesisRequest) -> Result<SpeechStream> {
        validate_text(&req.text)?;
        let text = rewrite_for_speech(&req.text);
        let stream = self.synth.stream_with(&text, &req.to_speech_options())?;
        Ok(stream)
    }
}

fn validate_text(text: &str) -> Result<()> {
    if !has_speakable_content(text) {
        return Err(Error::InvalidArgument(
            "input text must contain at least one letter or digit".into(),
        ));
    }
    Ok(())
}

/// True when `text` contains at least one alphanumeric character that TTS can normalize.
#[must_use]
pub fn has_speakable_content(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn infer_model_id(model_source: &std::path::Path) -> String {
    let raw = model_source.to_string_lossy();
    if let Some(stripped) = raw.strip_prefix("hf://") {
        let repo = stripped.split('@').next().unwrap_or(stripped);
        return repo.rsplit('/').next().unwrap_or(repo).to_string();
    }
    if model_source == std::path::Path::new(crate::config::DEFAULT_WEIGHTS_DIR) {
        return "phonon-4.5m-en-9voices".to_string();
    }
    model_source
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("phonon")
        .to_string()
}

fn register_builtin_aliases(synth: &mut Synth) {
    let existing = synth.voices();
    for &(name, id, _) in BUILTIN_VOICES {
        if existing.iter().any(|v| v == id)
            && !existing.iter().any(|v| v == name)
            && let Err(err) = synth.add_voice_alias(name, id)
        {
            tracing::warn!(voice = name, id, error = %err, "failed to register voice alias");
        }
    }
}

/// Convert mono `f32` samples in `[-1.0, 1.0]` to little-endian signed 16-bit PCM bytes.
#[must_use]
pub fn pcm_f32_to_i16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let quantized = (clamped * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&quantized.to_le_bytes());
    }
    out
}

/// Encode mono `f32` PCM samples into a complete RIFF/WAVE (`16-bit` PCM) byte buffer.
#[must_use]
pub fn encode_wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm_bytes = pcm_f32_to_i16_le(samples);
    let data_len = u32::try_from(pcm_bytes.len()).unwrap_or(u32::MAX);
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // Mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // Block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm_bytes);
    wav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_wav_header() {
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0, -1.0];
        let wav = encode_wav_bytes(&samples, 24_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + samples.len() * 2);
    }

    #[test]
    fn clamps_pcm_i16_conversion() {
        let bytes = pcm_f32_to_i16_le(&[2.0, -2.0]);
        assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), i16::MAX);
        assert_eq!(i16::from_le_bytes([bytes[2], bytes[3]]), -i16::MAX);
    }
}
