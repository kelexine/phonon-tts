// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Pure-Rust RIFF/WAVE decoder and 16 kHz mono resampler for STT input.

use std::fs;
use std::path::Path;

use crate::error::{Error, Result};

/// Decode a WAV byte buffer into mono `f32` samples resampled to `target_rate` Hz (e.g. 16,000).
pub fn decode_wav_to_mono(bytes: &[u8], target_rate: u32) -> Result<Vec<f32>> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::InvalidArgument("not a valid RIFF/WAVE file".into()));
    }

    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size =
            u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap_or([0; 4])) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        let chunk = &bytes[pos..end];

        if id == b"fmt " && chunk.len() >= 16 {
            let audio_fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
            fmt_info = Some((audio_fmt, channels, sample_rate, bits));
        } else if id == b"data" {
            data_slice = Some(chunk);
        }

        // RIFF chunks are padded to even byte boundaries.
        pos = end + (size % 2);
    }

    let (audio_fmt, channels, sample_rate, bits) =
        fmt_info.ok_or_else(|| Error::InvalidArgument("WAV missing fmt chunk".into()))?;
    let data = data_slice.ok_or_else(|| Error::InvalidArgument("WAV missing data chunk".into()))?;

    let mono = decode_samples(data, audio_fmt, channels.max(1) as usize, bits)?;
    Ok(resample_linear(&mono, sample_rate, target_rate))
}

/// Read a WAV file from disk and decode it to `target_rate` Hz mono `f32`.
pub fn load_wav_file(path: &Path, target_rate: u32) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    decode_wav_to_mono(&bytes, target_rate)
}

fn decode_samples(data: &[u8], audio_fmt: u16, channels: usize, bits: u16) -> Result<Vec<f32>> {
    match (audio_fmt, bits) {
        (1, 16) => {
            let frame_bytes = 2 * channels;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for &ch in frame.as_chunks::<2>().0 {
                    let s = i16::from_le_bytes(ch) as f32 / i16::MAX as f32;
                    sum += s;
                }
                out.push(sum / channels as f32);
            }
            Ok(out)
        }
        (3, 32) => {
            let frame_bytes = 4 * channels;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for &ch in frame.as_chunks::<4>().0 {
                    sum += f32::from_le_bytes(ch);
                }
                out.push(sum / channels as f32);
            }
            Ok(out)
        }
        _ => Err(Error::InvalidArgument(format!(
            "unsupported WAV format={audio_fmt} bits={bits}; use 16-bit PCM or 32-bit float"
        ))),
    }
}

/// Linearly resample mono `f32` audio from `in_rate` to `out_rate` with anti-aliasing when downsampling.
#[must_use]
pub fn resample_linear(samples: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate || samples.is_empty() || in_rate == 0 || out_rate == 0 {
        return samples.to_vec();
    }
    let filtered: Vec<f32>;
    let src: &[f32] = if in_rate > out_rate {
        let mut lp =
            crate::resample::LowPass4::butterworth(f64::from(in_rate), 0.45 * f64::from(out_rate));
        filtered = samples.iter().map(|&s| lp.process_sample(s)).collect();
        &filtered
    } else {
        samples
    };

    let ratio = f64::from(in_rate) / f64::from(out_rate);
    let out_len = ((src.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = src[idx.min(src.len() - 1)];
        let b = src[(idx + 1).min(src.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::encode_wav_bytes;

    #[test]
    fn decodes_and_resamples_24k_wav_to_16k() {
        let src = vec![0.25_f32; 2400]; // 0.1s at 24 kHz
        let wav = encode_wav_bytes(&src, 24_000);
        let decoded = decode_wav_to_mono(&wav, 16_000).unwrap();
        assert_eq!(decoded.len(), 1600);
        // After the low-pass filter settles, DC level matches 0.25.
        assert!((decoded[1500] - 0.25).abs() < 1e-2);
    }
}
