// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Incremental text chunker for low-latency streaming synthesis from LLM token streams.

/// Minimum buffer length before soft clause delimiters (`,` `;` `:`) trigger an emit.
const DEFAULT_SOFT_MIN_CHARS: usize = 48;

/// Buffers streaming text deltas and emits speakable phrases on natural boundaries.
#[derive(Clone, Debug)]
pub struct TextChunker {
    buffer: String,
    soft_min_chars: usize,
}

impl Default for TextChunker {
    fn default() -> Self {
        Self::new(DEFAULT_SOFT_MIN_CHARS)
    }
}

impl TextChunker {
    /// Create a chunker with a custom soft-clause threshold.
    #[must_use]
    pub fn new(soft_min_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            soft_min_chars,
        }
    }

    /// Push a text delta and return any complete phrases ready for synthesis.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        self.buffer.push_str(delta);
        self.drain_ready()
    }

    /// Flush any remaining buffered text at the end of a stream.
    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buffer.trim();
        if trimmed.is_empty() {
            self.buffer.clear();
            return None;
        }
        let out = trimmed.to_string();
        self.buffer.clear();
        Some(out)
    }

    fn drain_ready(&mut self) -> Vec<String> {
        let mut ready = Vec::new();
        while let Some(split_at) = self.next_boundary() {
            let chunk: String = self.buffer.drain(..split_at).collect();
            let trimmed = chunk.trim();
            if !trimmed.is_empty() {
                ready.push(trimmed.to_string());
            }
        }
        ready
    }

    fn next_boundary(&self) -> Option<usize> {
        for (idx, ch) in self.buffer.char_indices() {
            let end = idx + ch.len_utf8();
            if matches!(ch, '.' | '!' | '?' | '\n') {
                // Avoid splitting inside decimal numbers like "3.14".
                if ch == '.' && self.is_decimal_dot(idx) {
                    continue;
                }
                return Some(end);
            }
            if matches!(ch, ',' | ';' | ':') && idx >= self.soft_min_chars {
                return Some(end);
            }
        }
        None
    }

    fn is_decimal_dot(&self, dot_idx: usize) -> bool {
        let prev_digit = self.buffer[..dot_idx]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_digit());
        let next_digit = self.buffer[dot_idx + 1..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit());
        prev_digit && next_digit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_and_preserves_decimals() {
        let mut chunker = TextChunker::new(48);
        assert!(chunker.push("Pi is 3.14").is_empty());
        let out = chunker
            .push(" today. Next sentence!")
            .into_iter()
            .collect::<Vec<_>>();
        assert_eq!(out, vec!["Pi is 3.14 today.", "Next sentence!"]);
        assert_eq!(chunker.flush(), None);
    }

    #[test]
    fn splits_long_clause_on_comma() {
        let mut chunker = TextChunker::new(20);
        let out = chunker.push("When the streaming model runs locally, it speaks fast.");
        assert_eq!(
            out,
            vec!["When the streaming model runs locally,", "it speaks fast."]
        );
    }
}
