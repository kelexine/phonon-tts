// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Per-stage wall-clock timings for STT inference.

use std::time::{Duration, Instant};

/// Run `f` and return its result together with the wall time it took.
pub fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed())
}

/// Wall time spent in each stage of one transcribed chunk.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageTimings {
    pub frontend: Duration,
    pub encoder: Duration,
    pub decoder: Duration,
}

impl StageTimings {
    /// Sum of all stages.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.frontend + self.encoder + self.decoder
    }

    /// Compute time divided by audio duration; `None` when there is no audio.
    #[must_use]
    pub fn real_time_factor(&self, audio_secs: f32) -> Option<f32> {
        (audio_secs > 0.0).then(|| self.total().as_secs_f32() / audio_secs)
    }

    /// Emit one structured debug record for this chunk.
    pub fn log(&self, audio_secs: f32, tokens: usize) {
        tracing::debug!(
            audio_secs,
            tokens,
            frontend_ms = self.frontend.as_millis() as u64,
            encoder_ms = self.encoder.as_millis() as u64,
            decoder_ms = self.decoder.as_millis() as u64,
            rtf = self.real_time_factor(audio_secs),
            "stt stage timings"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_and_real_time_factor() {
        let t = StageTimings {
            frontend: Duration::from_millis(100),
            encoder: Duration::from_millis(300),
            decoder: Duration::from_millis(100),
        };
        assert_eq!(t.total(), Duration::from_millis(500));
        assert!((t.real_time_factor(2.0).unwrap() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn real_time_factor_is_none_without_audio() {
        assert!(StageTimings::default().real_time_factor(0.0).is_none());
    }

    #[test]
    fn timed_returns_the_closure_result() {
        let (value, elapsed) = timed(|| {
            std::thread::sleep(Duration::from_millis(5));
            7
        });
        assert_eq!(value, 7);
        assert!(elapsed >= Duration::from_millis(5));
    }
}
