// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Pure-Rust multi-format audio decoder (MP3, FLAC, OGG, AAC/M4A, WAV) via symphonia.

use std::fs;
use std::io::Cursor;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::capture::wav_in::resample_linear;
use crate::error::{Error, Result};

/// Decode audio bytes (MP3, FLAC, OGG, AAC/M4A, WAV, etc.) to mono `f32` at `target_rate` Hz.
pub fn decode_audio_to_mono(
    bytes: Vec<u8>,
    hint_ext: Option<&str>,
    target_rate: u32,
) -> Result<Vec<f32>> {
    let mut hint = Hint::new();
    if let Some(ext) = hint_ext {
        hint.with_extension(ext);
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| Error::InvalidArgument(format!("unsupported audio format: {e}")))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::InvalidArgument("no decodable audio track found".into()))?;

    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.ok_or_else(|| {
        Error::InvalidArgument("audio track is missing sample rate metadata".into())
    })?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| Error::InvalidArgument(format!("unsupported audio codec: {e}")))?;

    let mono = decode_all_packets(format.as_mut(), decoder.as_mut(), track_id)?;
    Ok(resample_linear(&mono, sample_rate, target_rate))
}

/// Read an audio file from disk (MP3, FLAC, OGG, M4A, WAV, etc.) and decode to `target_rate` Hz mono.
pub fn load_audio_file(path: &Path, target_rate: u32) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    let ext = path.extension().and_then(|e| e.to_str());
    decode_audio_to_mono(bytes, ext, target_rate)
}

fn decode_all_packets(
    format: &mut dyn symphonia::core::formats::FormatReader,
    decoder: &mut dyn symphonia::core::codecs::Decoder,
    track_id: u32,
) -> Result<Vec<f32>> {
    let mut mono = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => {
                return Err(Error::InvalidArgument(format!(
                    "audio stream read error: {err}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => append_mono_frame(&decoded, &mut sample_buf, &mut mono),
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(err) => {
                return Err(Error::InvalidArgument(format!("audio decode error: {err}")));
            }
        }
    }

    Ok(mono)
}

fn append_mono_frame(
    decoded: &symphonia::core::audio::AudioBufferRef<'_>,
    sample_buf: &mut Option<SampleBuffer<f32>>,
    mono: &mut Vec<f32>,
) {
    let spec = *decoded.spec();
    let channels = spec.channels.count().max(1);
    let capacity = decoded.capacity() as u64;

    let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(capacity, spec));
    if buf.len() < decoded.frames() * channels {
        *buf = SampleBuffer::<f32>::new(capacity, spec);
    }

    buf.copy_interleaved_ref(decoded.clone());
    let samples = buf.samples();
    let inv_ch = 1.0 / channels as f32;

    for frame in samples.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum * inv_ch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::encode_wav_bytes;

    #[test]
    fn decodes_wav_via_symphonia_and_resamples_to_16k() {
        let src = vec![0.25_f32; 2400];
        let wav = encode_wav_bytes(&src, 24_000);
        let decoded = decode_audio_to_mono(wav, Some("wav"), 16_000).unwrap();
        assert_eq!(decoded.len(), 1600);
        // After the anti-aliasing low-pass filter settles, DC level matches 0.25.
        assert!((decoded[1500] - 0.25).abs() < 1e-2);
    }
}
