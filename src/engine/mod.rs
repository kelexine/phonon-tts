// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Public exports for the TTS engine and streaming text chunker.

pub mod chunker;
pub mod pronounce;
pub mod tts;

pub use chunker::{TextChunker, sanitize_for_speech};
pub use pronounce::rewrite_for_speech;
pub use tts::{
    SynthesisRequest, TtsEngine, encode_wav_bytes, has_speakable_content, pcm_f32_to_i16_le,
};
