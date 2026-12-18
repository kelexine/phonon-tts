// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Public exports for the TTS engine and streaming text chunker.

pub mod chunker;
pub mod tts;

pub use chunker::TextChunker;
pub use tts::{SynthesisRequest, TtsEngine, encode_wav_bytes, pcm_f32_to_i16_le};
