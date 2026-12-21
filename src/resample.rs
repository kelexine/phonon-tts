// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Stateful linear resampler so streamed audio chunks join without phase glitches.

/// Two cascaded 2nd-order Butterworth biquad low-pass sections (`-24 dB/oct` rolloff).
///
/// Used as an anti-aliasing filter before downsampling so energy above the target Nyquist
/// frequency does not fold back into the speech band.
#[derive(Clone, Copy, Debug)]
pub struct LowPass4 {
    sections: [BiquadSection; 2],
}

#[derive(Clone, Copy, Debug)]
struct BiquadSection {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadSection {
    fn lowpass(k: f64, q: f64) -> Self {
        let k2 = k * k;
        let norm = 1.0 / (1.0 + k / q + k2);
        Self {
            b0: k2 * norm,
            b1: 2.0 * k2 * norm,
            b2: k2 * norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - k / q + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

impl LowPass4 {
    /// Design a true 4th-order Butterworth low-pass filter at `cutoff_hz` for `sample_rate` Hz.
    #[must_use]
    pub fn butterworth(sample_rate: f64, cutoff_hz: f64) -> Self {
        // Bilinear transform pre-warped normalized frequency.
        let k = (std::f64::consts::PI * cutoff_hz / sample_rate).tan();
        // Exact 4th-order Butterworth pole Qs: 1 / (2 * cos(pi/8)) and 1 / (2 * cos(3*pi/8)).
        const Q1: f64 = 0.541_196_100_146_197;
        const Q2: f64 = 1.306_562_964_876_376_5;
        Self {
            sections: [BiquadSection::lowpass(k, Q1), BiquadSection::lowpass(k, Q2)],
        }
    }

    /// Filter a single sample in-place (Direct Form II transposed).
    /// Non-finite inputs are replaced with `0.0` so a single NaN/Inf cannot poison the IIR state.
    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        let clean = if input.is_finite() { input } else { 0.0 };
        let x = self.sections[0].process_sample(f64::from(clean));
        self.sections[1].process_sample(x) as f32
    }

    /// Reset internal filter state.
    pub fn reset(&mut self) {
        self.sections[0].reset();
        self.sections[1].reset();
    }
}

/// Linear-interpolation resampler that carries its phase across calls.
///
/// Resampling every chunk independently restarts the interpolation phase and repeats the last
/// sample at each chunk edge, which drifts and clicks whenever the rate ratio is not an integer
/// (for example 24 kHz speech on a 44.1 kHz output device). This resampler keeps the fractional
/// read position and the previous sample, so feeding a signal in any chunking yields the same
/// output as feeding it in one piece.
#[derive(Clone, Debug)]
pub struct LinearResampler {
    /// Input samples advanced per output sample (`in_rate / out_rate`).
    step: f64,
    /// Position of the next output sample, in input-sample units relative to the current chunk.
    /// Index `-1` refers to the last sample of the previous chunk.
    pos: f64,
    /// Last sample of the previous chunk.
    prev: f32,
    /// Optional anti-aliasing low-pass filter active only when downsampling (`in_rate > out_rate`).
    antialias: Option<LowPass4>,
    passthrough: bool,
}

impl LinearResampler {
    /// Create a resampler converting `in_rate` Hz to `out_rate` Hz.
    ///
    /// Equal (or zero) rates produce a pass-through. Downsampling applies a
    /// stateful 4th-order Butterworth low-pass filter at `0.45 * out_rate`.
    #[must_use]
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let passthrough = in_rate == out_rate || in_rate == 0 || out_rate == 0;
        let antialias = if !passthrough && in_rate > out_rate {
            Some(LowPass4::butterworth(
                f64::from(in_rate),
                0.45 * f64::from(out_rate),
            ))
        } else {
            None
        };
        Self {
            step: if passthrough {
                1.0
            } else {
                f64::from(in_rate) / f64::from(out_rate)
            },
            pos: 0.0,
            prev: 0.0,
            antialias,
            passthrough,
        }
    }

    /// Resample `input`, appending the produced samples to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if self.passthrough {
            out.extend_from_slice(input);
            return;
        }

        let filtered: Vec<f32>;
        let src: &[f32] = if let Some(lp) = &mut self.antialias {
            filtered = input.iter().map(|&s| lp.process_sample(s)).collect();
            &filtered
        } else {
            input
        };

        let len = src.len() as isize;
        let prev = self.prev;
        loop {
            let base = self.pos.floor();
            let i0 = base as isize;
            if i0 + 1 >= len {
                break; // the interpolation partner has not arrived yet
            }
            let frac = (self.pos - base) as f32;
            let a = if i0 < 0 { prev } else { src[i0 as usize] };
            let b = src[(i0 + 1) as usize];
            out.push(a + (b - a) * frac);
            self.pos += self.step;
        }
        self.pos -= len as f64;
        self.prev = src[src.len() - 1];
    }

    /// Flush any remaining interpolated samples at end-of-stream by holding the final value.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.passthrough {
            return;
        }
        // `self.pos` is already relative to the end of the last chunk (`-1.0` == `self.prev`).
        while self.pos < 0.0 {
            out.push(self.prev);
            self.pos += self.step;
        }
        self.reset();
    }

    /// Resample an entire buffer in one shot, including the trailing boundary sample.
    #[must_use]
    pub fn resample_once(samples: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
        if in_rate == out_rate || samples.is_empty() || in_rate == 0 || out_rate == 0 {
            return samples.to_vec();
        }
        let ratio = f64::from(in_rate) / f64::from(out_rate);
        let out_len = ((samples.len() as f64) / ratio).ceil() as usize;
        let mut out = Vec::with_capacity(out_len);
        let mut rs = Self::new(in_rate, out_rate);
        rs.process(samples, &mut out);
        rs.finish(&mut out);
        out
    }

    /// Forget all carried state (for example after discarding queued audio).
    pub fn reset(&mut self) {
        self.pos = 0.0;
        self.prev = 0.0;
        if let Some(lp) = &mut self.antialias {
            lp.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_shot(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
        let mut rs = LinearResampler::new(in_rate, out_rate);
        let mut out = Vec::new();
        rs.process(input, &mut out);
        out
    }

    fn chunked(input: &[f32], chunk: usize, in_rate: u32, out_rate: u32) -> Vec<f32> {
        let mut rs = LinearResampler::new(in_rate, out_rate);
        let mut out = Vec::new();
        for piece in input.chunks(chunk) {
            rs.process(piece, &mut out);
        }
        out
    }

    fn tone(len: usize, rate: u32) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin() * 0.5)
            .collect()
    }

    #[test]
    fn equal_rates_pass_through_unchanged() {
        let input = vec![0.1, -0.2, 0.3];
        assert_eq!(one_shot(&input, 24_000, 24_000), input);
        assert_eq!(one_shot(&input, 0, 24_000), input);
    }

    #[test]
    fn downsampling_attenuates_frequencies_above_nyquist() {
        let in_rate = 48_000u32;
        let out_rate = 16_000u32;
        let len = 4800usize;
        // 14 kHz tone is well above 8 kHz Nyquist of 16 kHz output.
        let hf: Vec<f32> = (0..len)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 14_000.0 / in_rate as f32).sin())
            .collect();
        let out = one_shot(&hf, in_rate, out_rate);
        let tail = &out[out.len() / 2..];
        let rms = (tail.iter().map(|&s| s * s).sum::<f32>() / tail.len() as f32).sqrt();
        assert!(
            rms < 0.1,
            "expected strong anti-alias attenuation, got rms={rms}"
        );
    }

    #[test]
    fn lowpass4_sanitizes_nan_without_poisoning_state() {
        let mut lp = LowPass4::butterworth(48_000.0, 7_200.0);
        assert!(lp.process_sample(f32::NAN).is_finite());
        assert!(lp.process_sample(f32::INFINITY).is_finite());
        for _ in 0..200 {
            assert!(lp.process_sample(0.25).is_finite());
        }
        assert!((lp.process_sample(0.25) - 0.25).abs() < 1e-2);
    }

    #[test]
    fn upsampling_a_ramp_by_two_interpolates_midpoints() {
        let out = one_shot(&[0.0, 1.0, 2.0, 3.0], 24_000, 48_000);
        assert_eq!(out, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
    }

    #[test]
    fn any_chunking_matches_the_one_shot_result() {
        for (in_rate, out_rate) in [
            (24_000, 44_100),
            (24_000, 48_000),
            (48_000, 16_000),
            (44_100, 16_000),
        ] {
            let input = tone(9_600, in_rate);
            let reference = one_shot(&input, in_rate, out_rate);
            for chunk in [1, 2, 7, 64, 1_919, 5_000] {
                let got = chunked(&input, chunk, in_rate, out_rate);
                assert_eq!(
                    got.len(),
                    reference.len(),
                    "{in_rate}->{out_rate} chunk {chunk}"
                );
                for (a, b) in got.iter().zip(&reference) {
                    assert!((a - b).abs() < 1e-5, "{in_rate}->{out_rate} chunk {chunk}");
                }
            }
        }
    }

    #[test]
    fn a_linear_ramp_stays_perfectly_linear_across_chunk_edges() {
        // Per-chunk resampling shows up here as a kink at every chunk boundary.
        let input: Vec<f32> = (0..4_000).map(|i| i as f32 * 0.001).collect();
        let out = chunked(&input, 100, 24_000, 44_100);
        let max_second_diff = out
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_second_diff < 1e-5, "kink of {max_second_diff}");
    }

    #[test]
    fn output_length_tracks_the_rate_ratio_without_drift() {
        let input = vec![0.25_f32; 24_000]; // exactly one second
        let out = chunked(&input, 1_000, 24_000, 44_100);
        assert!(out.len().abs_diff(44_100) <= 2, "got {}", out.len());
    }

    #[test]
    fn resample_once_flushes_trailing_sample_to_ceil_length() {
        let out = LinearResampler::resample_once(&[0.0, 1.0, 2.0, 3.0], 24_000, 48_000);
        assert_eq!(out, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]);
        let exact = LinearResampler::resample_once(&[0.25; 2400], 24_000, 16_000);
        assert_eq!(exact.len(), 1600);
    }

    #[test]
    fn empty_input_is_a_no_op_and_reset_restarts_the_phase() {
        let mut rs = LinearResampler::new(24_000, 44_100);
        let mut out = Vec::new();
        rs.process(&[], &mut out);
        assert!(out.is_empty());

        rs.process(&[1.0; 50], &mut out);
        rs.reset();
        let mut again = Vec::new();
        rs.process(&[1.0; 50], &mut again);
        assert_eq!(out, again);
    }
}
