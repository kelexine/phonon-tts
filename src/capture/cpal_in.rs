// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-20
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
                    (f32::from(s) - 32_768.0) / 32_768.0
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

/// Absolute RMS below which audio is never treated as speech (the quiet-room default).
const DEFAULT_MIN_THRESHOLD: f32 = 0.004;

/// Speech must exceed the tracked noise floor by this factor to start an utterance (~9.5 dB).
const START_RATIO: f32 = 3.0;

/// An utterance keeps running while audio stays above this multiple of the noise floor (~6 dB).
const END_RATIO: f32 = 2.0;

/// Upper bound for adaptive thresholds, so a very loud room cannot make speech undetectable.
const MAX_ADAPTIVE_THRESHOLD: f32 = 0.25;

/// Length of one noise-floor measurement block.
const FLOOR_BLOCK_MS: usize = 100;

/// Number of blocks the noise floor looks back over (`30 x 100 ms = 3 s`).
const FLOOR_WINDOW_BLOCKS: usize = 30;

/// How often the `debug` level meter reports.
const METER_INTERVAL_MS: usize = 500;

/// Energy-based utterance segmenter for live microphone streams.
///
/// Speech start/end thresholds adapt to ambient noise. The noise floor is the minimum chunk RMS
/// seen over the last three seconds (minimum statistics): speech has gaps between words, steady
/// noise does not, so the minimum follows the room rather than the talker. In a quiet room the
/// thresholds stay at the absolute minimum (`0.004` RMS by default), so quiet mics stay responsive. Run with `RUST_LOG=debug` to watch the live level, floor and thresholds.
pub struct UtteranceSegmenter {
    buffer: Vec<f32>,
    pre_roll: VecDeque<f32>,
    pre_roll_samples: usize,
    in_speech: bool,
    speech_samples: usize,
    silent_samples: usize,
    min_threshold: f32,
    hangover_samples: usize,
    min_speech_samples: usize,
    max_utterance_samples: usize,
    floor_blocks: VecDeque<f32>,
    block_min: f32,
    block_filled: usize,
    block_samples: usize,
    meter_samples: usize,
    meter_interval_samples: usize,
}

impl UtteranceSegmenter {
    /// Create a segmenter tuned for 16 kHz speech (`200 ms` pre-roll, `850 ms` hangover, `20 s` cap).
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate as usize;
        let pre_roll_samples = (sr * 200) / 1000;
        Self {
            buffer: Vec::new(),
            pre_roll: VecDeque::with_capacity(pre_roll_samples),
            pre_roll_samples,
            in_speech: false,
            speech_samples: 0,
            silent_samples: 0,
            min_threshold: DEFAULT_MIN_THRESHOLD,
            hangover_samples: (sr * 85) / 100,
            min_speech_samples: sr / 3,
            max_utterance_samples: sr * 20,
            floor_blocks: VecDeque::with_capacity(FLOOR_WINDOW_BLOCKS + 1),
            block_min: f32::INFINITY,
            block_filled: 0,
            block_samples: ((sr * FLOOR_BLOCK_MS) / 1000).max(1),
            meter_samples: 0,
            meter_interval_samples: ((sr * METER_INTERVAL_MS) / 1000).max(1),
        }
    }

    /// Override the absolute minimum RMS threshold (default `0.004`).
    ///
    /// Raise it for a mic that hisses at a constant level; non-finite or non-positive values are
    /// ignored.
    #[must_use]
    pub fn with_min_threshold(mut self, rms: f32) -> Self {
        if rms.is_finite() && rms > 0.0 {
            self.min_threshold = rms;
        }
        self
    }

    /// Current estimate of the ambient noise level (RMS), or `0.0` before any audio arrives.
    #[must_use]
    pub fn noise_floor(&self) -> f32 {
        let tracked = self
            .floor_blocks
            .iter()
            .copied()
            .fold(self.block_min, f32::min);
        if tracked.is_finite() { tracked } else { 0.0 }
    }

    /// `(start, end)` RMS thresholds derived from the current noise floor.
    fn thresholds(&self) -> (f32, f32) {
        let floor = self.noise_floor();
        let ceiling = MAX_ADAPTIVE_THRESHOLD.max(self.min_threshold);
        let clamp = |ratio: f32| (ratio * floor).max(self.min_threshold).min(ceiling);
        (clamp(START_RATIO), clamp(END_RATIO))
    }

    fn track_noise_floor(&mut self, rms: f32, samples: usize) {
        self.block_min = self.block_min.min(rms);
        self.block_filled += samples;
        if self.block_filled >= self.block_samples {
            self.floor_blocks.push_back(self.block_min);
            if self.floor_blocks.len() > FLOOR_WINDOW_BLOCKS {
                self.floor_blocks.pop_front();
            }
            self.block_min = f32::INFINITY;
            self.block_filled = 0;
        }
    }

    fn emit_meter(&mut self, rms: f32, start: f32, end: f32, samples: usize) {
        self.meter_samples += samples;
        if self.meter_samples >= self.meter_interval_samples {
            self.meter_samples = 0;
            tracing::debug!(
                rms,
                noise_floor = self.noise_floor(),
                start_threshold = start,
                end_threshold = end,
                in_speech = self.in_speech,
                "vad level"
            );
        }
    }

    /// Push a 16 kHz chunk; returns `Some(utterance)` when a spoken segment completes.
    pub fn push(&mut self, chunk: &[f32]) -> Option<Vec<f32>> {
        if chunk.is_empty() {
            return None;
        }
        // Remove per-chunk DC offset and sanitize non-finite samples before measuring RMS.
        let mean = chunk.iter().filter(|v| v.is_finite()).copied().sum::<f32>()
            / chunk.len().max(1) as f32;
        let rms = (chunk
            .iter()
            .map(|&s| {
                let centered = if s.is_finite() { s - mean } else { 0.0 };
                centered * centered
            })
            .sum::<f32>()
            / chunk.len() as f32)
            .sqrt();

        self.track_noise_floor(rms, chunk.len());
        let (start_threshold, end_threshold) = self.thresholds();
        self.emit_meter(rms, start_threshold, end_threshold, chunk.len());
        // Hysteresis: harder to start than to continue, so soft syllables do not end an utterance.
        let threshold = if self.in_speech {
            end_threshold
        } else {
            start_threshold
        };

        if rms >= threshold {
            if !self.in_speech {
                self.in_speech = true;
                self.speech_samples = 0;
                self.buffer.extend(self.pre_roll.drain(..));
            }
            self.silent_samples = 0;
            self.speech_samples += chunk.len();
            self.buffer.extend_from_slice(chunk);
            if self.buffer.len() >= self.max_utterance_samples {
                return self.finish_utterance();
            }
            return None;
        }

        if self.in_speech {
            self.buffer.extend_from_slice(chunk);
            self.silent_samples += chunk.len();
            if self.silent_samples >= self.hangover_samples
                || self.buffer.len() >= self.max_utterance_samples
            {
                return self.finish_utterance();
            }
        } else {
            self.push_pre_roll(chunk);
        }
        None
    }

    /// Drop any partially collected utterance and pre-roll buffer, returning to idle.
    ///
    /// The learned noise floor is kept: the room did not change just because playback ended.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.pre_roll.clear();
        self.in_speech = false;
        self.speech_samples = 0;
        self.silent_samples = 0;
    }

    fn finish_utterance(&mut self) -> Option<Vec<f32>> {
        let had_enough_speech = self.speech_samples >= self.min_speech_samples;
        self.in_speech = false;
        self.speech_samples = 0;
        self.silent_samples = 0;
        if had_enough_speech {
            Some(std::mem::take(&mut self.buffer))
        } else {
            self.buffer.clear();
            None
        }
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
        // Alternating sign avoids zeroing out after per-chunk DC mean removal.
        (0..samples)
            .map(|i| if i % 2 == 0 { 0.3 } else { -0.3 })
            .collect()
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
    fn rejects_short_click_even_after_hangover() {
        let mut seg = UtteranceSegmenter::new(RATE);
        assert!(seg.push(&loud(500)).is_none()); // ~31 ms click (< 333 ms min speech)
        assert!(seg.push(&silence(16_000)).is_none());
    }

    #[test]
    fn caps_utterance_length_under_continuous_noise() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut emitted = None;
        for _ in 0..25 {
            if let Some(u) = seg.push(&loud(16_000)) {
                emitted = Some(u);
                break;
            }
        }
        let u = emitted.expect("max utterance cap should flush");
        assert_eq!(u.len(), RATE as usize * 20);
    }

    #[test]
    fn ignores_pure_dc_offset_as_silence() {
        let mut seg = UtteranceSegmenter::new(RATE);
        assert!(seg.push(&vec![0.2; 16_000]).is_none());
        assert!(seg.push(&silence(16_000)).is_none());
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

    // ---- adaptive noise floor ------------------------------------------------------------

    /// 10 ms chunks, as a real capture callback would deliver.
    const CHUNK: usize = 160;

    /// Deterministic uniform noise with the requested RMS (a stand-in for street/generator hum).
    fn noise(samples: usize, rms: f32, seed: &mut u32) -> Vec<f32> {
        let amp = rms * 3.0_f32.sqrt(); // uniform in [-amp, amp] has RMS amp / sqrt(3)
        (0..samples)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = (*seed >> 8) as f32 / (1u32 << 24) as f32; // [0, 1)
                (unit * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// Speech stand-in: a 200 Hz tone (RMS ~0.21) riding on the room noise.
    fn speech_over(noise_rms: f32, samples: usize, seed: &mut u32) -> Vec<f32> {
        noise(samples, noise_rms, seed)
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                let t = i as f32 / RATE as f32;
                n + 0.3 * (2.0 * std::f32::consts::PI * 200.0 * t).sin()
            })
            .collect()
    }

    /// Feed `signal` in 10 ms chunks and collect every utterance emitted.
    fn feed(seg: &mut UtteranceSegmenter, signal: &[f32]) -> Vec<Vec<f32>> {
        signal
            .chunks(CHUNK)
            .filter_map(|chunk| seg.push(chunk))
            .collect()
    }

    #[test]
    fn steady_room_noise_above_the_fixed_threshold_never_produces_utterances() {
        // 0.03 RMS is twice the old fixed 0.015 gate: the old segmenter treated it as speech.
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 1;
        let utterances = feed(&mut seg, &noise(RATE as usize * 8, 0.03, &mut seed));
        assert!(utterances.is_empty());
        // After adapting, the room is idle rather than stuck "in speech".
        assert!(!seg.in_speech);
        assert!(seg.noise_floor() > 0.02);
    }

    #[test]
    fn speech_over_noisy_room_is_segmented_exactly_once() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 7;
        let mut signal = noise(RATE as usize * 2, 0.03, &mut seed);
        signal.extend(speech_over(0.03, RATE as usize, &mut seed)); // 1 s of speech
        signal.extend(noise(RATE as usize * 2, 0.03, &mut seed));

        let utterances = feed(&mut seg, &signal);
        assert_eq!(utterances.len(), 1, "got {} utterances", utterances.len());
        let len = utterances[0].len();
        assert!(len >= RATE as usize, "utterance too short: {len}");
        assert!(len <= RATE as usize * 3, "utterance too long: {len}");
    }

    #[test]
    fn fluctuating_noise_with_bursts_recovers_to_idle() {
        // Generator hum, then a motorbike-like burst, then hum again.
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 99;
        let mut signal = noise(RATE as usize * 4, 0.04, &mut seed);
        signal.extend(noise(RATE as usize / 2, 0.4, &mut seed)); // 0.5 s burst
        signal.extend(noise(RATE as usize * 6, 0.04, &mut seed));
        let _ = feed(&mut seg, &signal);
        assert!(!seg.in_speech, "segmenter stuck in speech after the burst");
    }

    #[test]
    fn noise_floor_falls_again_when_the_room_goes_quiet() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 3;
        let _ = feed(&mut seg, &noise(RATE as usize * 4, 0.05, &mut seed));
        assert!(seg.noise_floor() > 0.03);
        // The window is 3 s, so 4 s of near-silence must age the old noise out completely.
        let _ = feed(&mut seg, &noise(RATE as usize * 4, 0.001, &mut seed));
        assert!(seg.noise_floor() < 0.005, "floor {}", seg.noise_floor());
    }

    #[test]
    fn quiet_room_keeps_the_original_absolute_threshold() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 5;
        // 0.002 RMS room noise is below the 0.004 default floor: ignored.
        assert!(feed(&mut seg, &noise(RATE as usize * 3, 0.002, &mut seed)).is_empty());
        // Speech above the threshold still segments cleanly.
        let utterances = feed(&mut seg, &speech_over(0.002, RATE as usize, &mut seed));
        assert!(utterances.is_empty()); // still inside the hangover
        let done = feed(&mut seg, &noise(RATE as usize * 2, 0.002, &mut seed));
        assert_eq!(done.len(), 1);
    }

    #[test]
    fn min_threshold_override_is_respected_and_garbage_is_ignored() {
        let mut high = UtteranceSegmenter::new(RATE).with_min_threshold(0.5);
        assert!(high.push(&loud(8_000)).is_none());
        assert!(high.push(&silence(16_000)).is_none()); // 0.3 RMS never reached 0.5

        for bad in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
            let seg = UtteranceSegmenter::new(RATE).with_min_threshold(bad);
            assert!((seg.min_threshold - DEFAULT_MIN_THRESHOLD).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn reset_keeps_the_learned_noise_floor() {
        let mut seg = UtteranceSegmenter::new(RATE);
        let mut seed = 11;
        let _ = feed(&mut seg, &noise(RATE as usize * 2, 0.04, &mut seed));
        let before = seg.noise_floor();
        seg.reset();
        assert!((seg.noise_floor() - before).abs() < f32::EPSILON);
    }
}
