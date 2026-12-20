// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Library root exporting the Phonon TTS engine, Moonshine STT engine, audio I/O, and server.

pub mod capture;
pub mod config;
#[cfg(feature = "download")]
pub mod download;
pub mod engine;
pub mod error;
pub mod llm;

#[cfg(feature = "playback")]
pub mod playback;
pub mod resample;

#[cfg(feature = "server")]
pub mod server;

#[cfg(feature = "stt")]
pub mod stt;

pub use config::{BUILTIN_VOICES, EngineConfig, QuantMode, resolve_voice_name};
pub use engine::{SynthesisRequest, TextChunker, TtsEngine};
pub use error::{Error, Result};
#[cfg(feature = "stt")]
pub use stt::{SttConfig, SttEngine, SttQuantMode};
