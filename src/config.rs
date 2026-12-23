// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Configuration, voice aliases, and quant/device options for phonon-tts.

use std::path::PathBuf;

use clap::ValueEnum;
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant};

/// Built-in voices for `gradium/phonon-4.5m-en-9voices`: `(friendly_name, checkpoint_id, gender)`.
pub const BUILTIN_VOICES: &[(&str, &str, &str)] = &[
    ("Tilly", "4rdlkbxRv4m3UQTW.ba7a5a45@300", "female"),
    ("Reuben", "CF0NgaMwHMMrHZn0.ba7a5a45@300", "male"),
    ("Sterling", "6MFfc37kq0sBjBjy.ba7a5a45@300", "male"),
    ("Russell", "_6Aslh2DxfmnRLmP.ba7a5a45@300", "male"),
    ("Toby", "dME3IWyZBvmh1n1q.ba7a5a45@300", "male"),
    ("Harper", "4SZHfMpw-p46Ywgs.ba7a5a45@300", "female"),
    ("Marlowe", "Bla6SbVMczYnOhfK.ba7a5a45@300", "female"),
    ("Brooklyn", "D6COLz20Hw7uh3UK.ba7a5a45@300", "female"),
    ("Freya", "GgfEkEJtxZR7gnpy.ba7a5a45@300", "female"),
];

/// Default local directory containing model weights and tokenizer.
pub const DEFAULT_WEIGHTS_DIR: &str = "weights";

/// Default voice used when none is specified.
pub const DEFAULT_VOICE: &str = "Tilly";

/// Quantization format selectable from CLI or config.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum QuantMode {
    /// 8-bit quantized GGUF (`model.q8.gguf`).
    #[default]
    Q8,
    /// Full-precision safetensors (`model.safetensors`).
    F32,
}

impl From<QuantMode> for Quant {
    fn from(mode: QuantMode) -> Self {
        match mode {
            QuantMode::Q8 => Self::Q80,
            QuantMode::F32 => Self::F32,
        }
    }
}

/// Configuration for initializing [`crate::engine::TtsEngine`].
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Path to the local checkpoint directory (or `hf://` repo when `hub` feature is enabled).
    pub model_source: PathBuf,
    /// Weight quantization mode.
    pub quant: QuantMode,
    /// Language used for text normalization.
    pub lang: Lang,
    /// Target compute device.
    pub device: DeviceKind,
    /// Default voice name or ID.
    pub default_voice: Option<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_source: PathBuf::from(DEFAULT_WEIGHTS_DIR),
            quant: QuantMode::Q8,
            lang: Lang::En,
            device: DeviceKind::Cpu,
            default_voice: None,
        }
    }
}

/// Resolve a friendly voice name (case-insensitive) to its checkpoint ID, or pass through unknown IDs.
#[must_use]
pub fn resolve_voice_name(input: &str) -> String {
    let trimmed = input.trim();
    for &(name, id, _) in BUILTIN_VOICES {
        if name.eq_ignore_ascii_case(trimmed) {
            return id.to_string();
        }
    }
    trimmed.to_string()
}

/// Return a comma-separated list of all built-in friendly voice names.
#[must_use]
pub fn builtin_voice_names() -> String {
    BUILTIN_VOICES
        .iter()
        .map(|&(name, _, _)| name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Check whether `input` matches a built-in voice name or checkpoint ID.
#[must_use]
pub fn is_builtin_voice(input: &str) -> bool {
    let trimmed = input.trim();
    BUILTIN_VOICES
        .iter()
        .any(|&(name, id, _)| name.eq_ignore_ascii_case(trimmed) || id == trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_builtin_voice_case_insensitively() {
        assert_eq!(
            resolve_voice_name("harper"),
            "4SZHfMpw-p46Ywgs.ba7a5a45@300"
        );
        assert_eq!(
            resolve_voice_name("  tilly "),
            "4rdlkbxRv4m3UQTW.ba7a5a45@300"
        );
        assert_eq!(
            resolve_voice_name("4rdlkbxRv4m3UQTW.ba7a5a45@300"),
            "4rdlkbxRv4m3UQTW.ba7a5a45@300"
        );
    }

    #[test]
    fn default_config_leaves_voice_unset() {
        assert!(EngineConfig::default().default_voice.is_none());
    }
}
