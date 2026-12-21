// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Public exports for audio input (multi-format decoder, WAV decoder, optional mic capture).

#[cfg(feature = "stt")]
pub mod audio_in;
#[cfg(feature = "playback")]
pub mod cpal_in;
pub mod split;
pub mod wav_in;

#[cfg(feature = "stt")]
pub use audio_in::{decode_audio_to_mono, load_audio_file};
#[cfg(feature = "playback")]
pub use cpal_in::{MicCapture, UtteranceSegmenter};
pub use wav_in::{decode_wav_to_mono, load_wav_file, resample_linear};
