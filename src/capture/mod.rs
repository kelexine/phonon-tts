// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Public exports for audio input (WAV decoder + optional cpal mic capture).

#[cfg(feature = "playback")]
pub mod cpal_in;
pub mod wav_in;

#[cfg(feature = "playback")]
pub use cpal_in::{MicCapture, UtteranceSegmenter};
pub use wav_in::{decode_wav_to_mono, load_wav_file, resample_linear};
