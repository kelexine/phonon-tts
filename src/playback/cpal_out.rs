// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Cross-platform cpal audio sink for streaming 24 kHz mono f32 PCM playback.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use crate::error::{Error, Result};

/// Live audio output player backed by `cpal`.
pub struct AudioPlayer {
    queue: Arc<Mutex<VecDeque<f32>>>,
    _stream: Stream,
    input_rate: u32,
    output_rate: u32,
}

impl AudioPlayer {
    /// Open the default audio output device and start a streaming playback thread.
    pub fn open(input_rate: u32) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| Error::Playback("no default audio output device found".into()))?;

        let (config, sample_format) = select_output_config(&device, input_rate)?;
        let output_rate = config.sample_rate.0;
        let channels = usize::from(config.channels);
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::new()));

        let stream = build_output_stream(&device, &config, sample_format, channels, &queue)?;
        stream
            .play()
            .map_err(|e| Error::Playback(format!("failed to start audio stream: {e}")))?;

        Ok(Self {
            queue,
            _stream: stream,
            input_rate,
            output_rate,
        })
    }

    /// Enqueue mono `f32` samples at the engine's sample rate for immediate playback.
    pub fn push_samples(&self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let resampled = resample_linear(samples, self.input_rate, self.output_rate);
        if let Ok(mut guard) = self.queue.lock() {
            guard.extend(resampled);
        }
    }

    /// Block until all currently queued audio samples have been consumed by the device.
    pub fn drain(&self) {
        loop {
            let empty = self.queue.lock().map(|q| q.is_empty()).unwrap_or(true);
            if empty {
                break;
            }
            thread::sleep(Duration::from_millis(15));
        }
        // Give the hardware ring buffer a brief moment to finish the last frame.
        thread::sleep(Duration::from_millis(60));
    }
}

fn select_output_config(
    device: &cpal::Device,
    preferred_rate: u32,
) -> Result<(StreamConfig, SampleFormat)> {
    let supported = device
        .supported_output_configs()
        .map_err(|e| Error::Playback(format!("failed to query output configs: {e}")))?;

    for range in supported {
        if range.min_sample_rate().0 <= preferred_rate
            && range.max_sample_rate().0 >= preferred_rate
            && range.sample_format() == SampleFormat::F32
        {
            let cfg = range.with_sample_rate(cpal::SampleRate(preferred_rate));
            return Ok((cfg.into(), SampleFormat::F32));
        }
    }

    let default_cfg = device
        .default_output_config()
        .map_err(|e| Error::Playback(format!("failed to get default output config: {e}")))?;
    let format = default_cfg.sample_format();
    Ok((default_cfg.into(), format))
}

fn build_output_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    channels: usize,
    queue: &Arc<Mutex<VecDeque<f32>>>,
) -> Result<Stream> {
    let q = Arc::clone(queue);
    let err_fn = |err| tracing::error!(error = %err, "audio output stream error");

    let stream = match format {
        SampleFormat::F32 => device.build_output_stream(
            config,
            move |data: &mut [f32], _| fill_frames(data, channels, &q, |s| s),
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            config,
            move |data: &mut [i16], _| {
                fill_frames(data, channels, &q, |s| {
                    (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
                });
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            config,
            move |data: &mut [u16], _| {
                fill_frames(data, channels, &q, |s| {
                    ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32).round() as u16
                });
            },
            err_fn,
            None,
        ),
        other => {
            return Err(Error::Playback(format!(
                "unsupported audio sample format: {other:?}"
            )));
        }
    };

    stream.map_err(|e| Error::Playback(format!("failed to build output stream: {e}")))
}

fn fill_frames<T: Copy>(
    output: &mut [T],
    channels: usize,
    queue: &Arc<Mutex<VecDeque<f32>>>,
    convert: impl Fn(f32) -> T,
) {
    let mut guard = queue.lock().ok();
    for frame in output.chunks_mut(channels.max(1)) {
        let sample = guard.as_mut().and_then(|q| q.pop_front()).unwrap_or(0.0);
        let converted = convert(sample);
        for ch in frame {
            *ch = converted;
        }
    }
}

fn resample_linear(samples: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(in_rate) / f64::from(out_rate);
    let out_len = ((samples.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx.min(samples.len() - 1)];
        let b = samples[(idx + 1).min(samples.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_resample_preserves_identity_and_scales_length() {
        let input = vec![0.0_f32, 0.5, 1.0, 0.5];
        assert_eq!(resample_linear(&input, 24_000, 24_000), input);
        let up = resample_linear(&input, 24_000, 48_000);
        assert_eq!(up.len(), 8);
    }
}
