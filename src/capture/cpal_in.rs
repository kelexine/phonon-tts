// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Cross-platform cpal 16 kHz mono microphone capture and energy-based utterance segmenter.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use crate::error::{Error, Result};
use crate::resample::LinearResampler;

/// Live microphone capture stream producing 16 kHz mono `f32` chunks.
pub struct MicCapture {
    rx: Receiver<Vec<f32>>,
    _stream: Stream,
}

impl MicCapture {
    /// Open the default audio input device and stream resampled 16 kHz mono chunks.
    pub fn open(target_rate: u32) -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| Error::Playback("no default audio input device found".into()))?;

        let default_cfg = device
            .default_input_config()
            .map_err(|e| Error::Playback(format!("failed to get default input config: {e}")))?;
        let format = default_cfg.sample_format();
        let config: StreamConfig = default_cfg.into();
        let in_rate = config.sample_rate.0;
        let channels = usize::from(config.channels).max(1);

        let (tx, rx) = mpsc::channel::<Vec<f32>>();
        let stream =
            build_input_stream(&device, &config, format, channels, in_rate, target_rate, tx)?;
        stream
            .play()
            .map_err(|e| Error::Playback(format!("failed to start mic stream: {e}")))?;

        Ok(Self {
            rx,
            _stream: stream,
        })
    }

    /// Receive the next chunk of 16 kHz mono audio samples.
    pub fn recv(&self) -> Result<Vec<f32>> {
        self.rx
            .recv()
            .map_err(|_| Error::Playback("microphone stream closed".into()))
    }

    /// Discard every chunk currently queued and return how many were dropped.
    ///
    /// Use this after the assistant finishes speaking: the queue then holds the assistant's own
    /// voice (picked up by the microphone) and must not be mistaken for the user.
    pub fn drain_pending(&self) -> usize {
        let mut dropped = 0;
        while self.rx.try_recv().is_ok() {
            dropped += 1;
        }
        dropped
    }
}

fn build_input_stream(
    device: &cpal::Device,
    config: &StreamConfig,
    format: SampleFormat,
    channels: usize,
    in_rate: u32,
    target_rate: u32,
    tx: mpsc::Sender<Vec<f32>>,
) -> Result<Stream> {
    let err_fn = |err| tracing::error!(error = %err, "microphone input stream error");
    let mut resampler = LinearResampler::new(in_rate, target_rate);
    let stream = match format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| emit_mono(data, channels, &mut resampler, &tx, |s| s),
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                emit_mono(data, channels, &mut resampler, &tx, |s| {
                    f32::from(s) / f32::from(i16::MAX)
                });
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_input_stream(
            config,
            move |data: &[u16], _| {
                emit_mono(data, channels, &mut resampler, &tx, |s| {
                    (f32::from(s) / f32::from(u16::MAX)) * 2.0 - 1.0
                });
            },
            err_fn,
            None,
        ),
        other => {
            return Err(Error::Playback(format!(
                "unsupported mic sample format: {other:?}"
            )));
        }
    };
    stream.map_err(|e| Error::Playback(format!("failed to build mic stream: {e}")))
}

fn emit_mono<T: Copy>(
    data: &[T],
    channels: usize,
    resampler: &mut LinearResampler,
    tx: &mpsc::Sender<Vec<f32>>,
    to_f32: impl Fn(T) -> f32,
) {
    let mut mono = Vec::with_capacity(data.len() / channels);
    for frame in data.chunks_exact(channels) {
        let sum: f32 = frame.iter().map(|&s| to_f32(s)).sum();
        mono.push(sum / channels as f32);
    }
    let mut resampled = Vec::with_capacity(mono.len());
    resampler.process(&mono, &mut resampled);
    if !resampled.is_empty() {
        let _ = tx.send(resampled);
    }
}

/// Simple energy-based utterance segmenter for live microphone streams.
pub struct UtteranceSegmenter {
    buffer: Vec<f32>,
    pre_roll: VecDeque<f32>,
    pre_roll_samples: usize,
    in_speech: bool,
    silent_samples: usize,
    rms_threshold: f32,
    hangover_samples: usize,
    min_utterance_samples: usize,
}

impl UtteranceSegmenter {
    /// Create a segmenter tuned for 16 kHz speech (`200 ms` pre-roll, `~850 ms` silence hangover).
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        let pre_roll_samples = (sample_rate as usize * 200) / 1000;
        Self {
            buffer: Vec::new(),
            pre_roll: VecDeque::with_capacity(pre_roll_samples),
            pre_roll_samples,
            in_speech: false,
            silent_samples: 0,
            rms_threshold: 0.015,
            hangover_samples: (sample_rate as usize * 85) / 100,
            min_utterance_samples: sample_rate as usize / 3,
        }
    }

    /// Push a 16 kHz chunk; returns `Some(utterance)` when a spoken segment completes.
    pub fn push(&mut self, chunk: &[f32]) -> Option<Vec<f32>> {
        if chunk.is_empty() {
            return None;
        }
        let rms = (chunk.iter().map(|&s| s * s).sum::<f32>() / chunk.len() as f32).sqrt();

        if rms >= self.rms_threshold {
            if !self.in_speech {
                self.in_speech = true;
                self.buffer.extend(self.pre_roll.drain(..));
            }
            self.silent_samples = 0;
            self.buffer.extend_from_slice(chunk);
            return None;
        }

        if self.in_speech {
            self.buffer.extend_from_slice(chunk);
            self.silent_samples += chunk.len();
            if self.silent_samples >= self.hangover_samples {
                self.in_speech = false;
                self.silent_samples = 0;
                if self.buffer.len() >= self.min_utterance_samples {
                    return Some(std::mem::take(&mut self.buffer));
                }
                self.buffer.clear();
            }
        } else {
            self.push_pre_roll(chunk);
        }
        None
    }

    /// Drop any partially collected utterance and pre-roll buffer, returning to idle.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.pre_roll.clear();
        self.in_speech = false;
        self.silent_samples = 0;
    }

    fn push_pre_roll(&mut self, chunk: &[f32]) {
        if self.pre_roll_samples == 0 {
            return;
        }
        self.pre_roll.extend(chunk.iter().copied());
        if self.pre_roll.len() > self.pre_roll_samples {
            let excess = self.pre_roll.len() - self.pre_roll_samples;
            self.pre_roll.drain(..excess);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    fn loud(samples: usize) -> Vec<f32> {
        vec![0.3; samples]
    }

    fn silence(samples: usize) -> Vec<f32> {
        vec![0.0; samples]
    }

    #[test]
    fn emits_an_utterance_after_the_silence_hangover() {
        let mut seg = UtteranceSegmenter::new(RATE);
        assert!(seg.push(&loud(8_000)).is_none());
        assert!(seg.push(&silence(4_000)).is_none());
        let utterance = seg.push(&silence(12_000)).expect("hangover elapsed");
        assert!(utterance.len() >= 8_000);
    }

    #[test]
    fn pre_roll_prepends_leading_audio_before_onset() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let pre = vec![0.005_f32; 4_000]; // 250 ms quiet onset (> 200 ms cap)
        assert!(seg.push(&pre).is_none());
        assert!(seg.push(&loud(6_000)).is_none());
        let utterance = seg.push(&silence(14_000)).expect("hangover elapsed");
        assert_eq!(utterance.len(), 3_200 + 6_000 + 14_000);
        assert!((utterance[0] - 0.005).abs() < 1e-6);
    }

    #[test]
    fn reset_discards_a_partial_utterance() {
        let mut seg = UtteranceSegmenter::new(RATE);
        assert!(seg.push(&loud(8_000)).is_none());
        seg.reset();
        // Without the reset this silence would complete the earlier speech.
        assert!(seg.push(&silence(16_000)).is_none());
    }
}
