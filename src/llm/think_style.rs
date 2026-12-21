// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Pure streaming styler that renders `<think>` reasoning dimmed and italic on a terminal.

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// SGR: dim + italic.
const STYLE_ON: &str = "\x1b[2;3m";

/// SGR: reset all attributes.
pub const STYLE_RESET: &str = "\x1b[0m";

/// Wraps `<think>…</think>` spans (tags included) in dim/italic ANSI styling.
///
/// Feed it streamed deltas; it returns the text to print. A tag split across deltas is held back
/// until it can be recognised. When disabled (no color support) text passes through untouched.
#[derive(Debug, Default)]
pub struct ThinkStyler {
    enabled: bool,
    in_think: bool,
    /// Trailing bytes that may be the start of a tag split across deltas.
    held: String,
}

impl ThinkStyler {
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Consume one streamed delta and return the text that is ready to print.
    pub fn push(&mut self, delta: &str) -> String {
        if !self.enabled {
            return delta.to_owned();
        }
        let mut input = std::mem::take(&mut self.held);
        input.push_str(delta);
        let mut rest = input.as_str();
        let mut out = String::with_capacity(input.len() + 16);

        loop {
            let tag = if self.in_think {
                THINK_CLOSE
            } else {
                THINK_OPEN
            };
            let Some(pos) = rest.find(tag) else {
                let split = rest.len() - partial_suffix_len(rest, tag);
                out.push_str(&rest[..split]);
                self.held = rest[split..].to_owned();
                return out;
            };
            out.push_str(&rest[..pos]);
            if self.in_think {
                out.push_str(THINK_CLOSE);
                out.push_str(STYLE_RESET);
            } else {
                out.push_str(STYLE_ON);
                out.push_str(THINK_OPEN);
            }
            self.in_think = !self.in_think;
            rest = &rest[pos + tag.len()..];
        }
    }

    /// End of stream: release any held text and close a still-open style so the terminal is
    /// never left dimmed.
    pub fn finish(&mut self) -> String {
        let mut out = std::mem::take(&mut self.held);
        if self.enabled && self.in_think {
            out.push_str(STYLE_RESET);
        }
        self.in_think = false;
        out
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of the ASCII `tag`.
fn partial_suffix_len(text: &str, tag: &str) -> usize {
    let (text, tag) = (text.as_bytes(), tag.as_bytes());
    (1..tag.len().min(text.len() + 1))
        .rev()
        .find(|&k| text.ends_with(&tag[..k]))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(enabled: bool, deltas: &[&str]) -> String {
        let mut styler = ThinkStyler::new(enabled);
        let mut out: String = deltas.iter().map(|d| styler.push(d)).collect();
        out.push_str(&styler.finish());
        out
    }

    #[test]
    fn disabled_passes_everything_through() {
        let text = "a <think>b</think> c";
        assert_eq!(run(false, &[text]), text);
    }

    #[test]
    fn styles_the_span_including_its_tags() {
        assert_eq!(
            run(true, &["Hi <think>plan</think>Done"]),
            "Hi \x1b[2;3m<think>plan</think>\x1b[0mDone"
        );
    }

    #[test]
    fn handles_tags_split_across_deltas() {
        let whole = run(true, &["Hi <think>plan</think>Done"]);
        assert_eq!(
            run(true, &["Hi <thi", "nk>pl", "an</th", "ink>Done"]),
            whole
        );
        let one_by_one: Vec<String> = "Hi <think>plan</think>Done"
            .chars()
            .map(String::from)
            .collect();
        let refs: Vec<&str> = one_by_one.iter().map(String::as_str).collect();
        assert_eq!(run(true, &refs), whole);
    }

    #[test]
    fn plain_text_is_not_delayed() {
        let mut styler = ThinkStyler::new(true);
        assert_eq!(styler.push("Hello there."), "Hello there.");
    }

    #[test]
    fn a_trailing_lone_bracket_is_held_then_released() {
        let mut styler = ThinkStyler::new(true);
        assert_eq!(styler.push("a<"), "a");
        assert_eq!(styler.finish(), "<");
    }

    #[test]
    fn an_unterminated_block_is_closed_at_the_end() {
        assert_eq!(
            run(true, &["<think>still thinking"]),
            "\x1b[2;3m<think>still thinking\x1b[0m"
        );
    }

    #[test]
    fn multiple_blocks_and_multibyte_text() {
        assert_eq!(
            run(true, &["é<think>à</think>ö<think>ü</think>"]),
            "é\x1b[2;3m<think>à</think>\x1b[0mö\x1b[2;3m<think>ü</think>\x1b[0m"
        );
        assert_eq!(
            run(true, &["héllo <", "think>x</think>"]),
            "héllo \x1b[2;3m<think>x</think>\x1b[0m"
        );
    }
}
