// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Quiet-point search shared by the STT chunker, the /ws/stt segmenter and the mic VAD.

/// Half-window in seconds searched around a boundary for the quietest split point.
pub const SPLIT_SEARCH_HALF_SECS: usize = 2;

/// Energy analysis window length in milliseconds when picking a quiet split point.
pub const SPLIT_RMS_WINDOW_MS: usize = 50;

/// Pick the quietest `win`-sample frame whose start lies in `[lo, hi]`; returns its centre.
///
/// `hi` is clamped so the last frame always fits inside `samples`.
#[must_use]
pub fn find_quietest_point(samples: &[f32], lo: usize, hi: usize, win: usize) -> Option<usize> {
    let hi = hi.min(samples.len().saturating_sub(win));
    if lo >= hi {
        return None;
    }
    let mut best_pos = lo;
    let mut best_energy = f32::INFINITY;
    let mut pos = lo;
    while pos <= hi {
        let energy: f32 = samples[pos..pos + win].iter().map(|&s| s * s).sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + win / 2;
        }
        pos += win;
    }
    Some(best_pos)
}

/// Find a quiet split point near the end of a full segment (`[len - 2 s, len]`).
///
/// Falls back to `samples.len()` when the slice is too short to search.
#[must_use]
pub fn find_segment_split(samples: &[f32], sample_rate: u32) -> usize {
    let sr = sample_rate as usize;
    let win = (sr * SPLIT_RMS_WINDOW_MS / 1000).max(1);
    let len = samples.len();
    let lo = len.saturating_sub(sr * SPLIT_SEARCH_HALF_SECS).max(win);
    let hi = len.saturating_sub(win);
    find_quietest_point(samples, lo, hi, win).unwrap_or(len)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;

    #[test]
    fn segment_split_lands_in_the_valley_inside_the_last_two_seconds() {
        let sr = SR as usize;
        let mut pcm = vec![0.4_f32; sr * 20];
        let (start, end) = (sr * 19, sr * 19 + sr / 5);
        pcm[start..end].fill(0.0);
        let split = find_segment_split(&pcm, SR);
        assert!((start..=end).contains(&split), "split at {split}");
    }

    #[test]
    fn segment_split_ignores_valleys_older_than_two_seconds() {
        let sr = SR as usize;
        let mut pcm = vec![0.4_f32; sr * 20];
        pcm[sr * 5..sr * 6].fill(0.0);
        let split = find_segment_split(&pcm, SR);
        assert!(split >= sr * 18, "split at {split}");
    }

    #[test]
    fn short_input_falls_back_to_its_length() {
        assert_eq!(find_segment_split(&[0.1; 10], SR), 10);
        assert_eq!(find_segment_split(&[], SR), 0);
    }

    #[test]
    fn out_of_range_hi_is_clamped_instead_of_panicking() {
        let pcm = vec![0.2_f32; 1_000];
        assert!(find_quietest_point(&pcm, 0, 10_000, 100).is_some());
        assert_eq!(find_quietest_point(&pcm, 900, 10_000, 100), None);
    }
}
