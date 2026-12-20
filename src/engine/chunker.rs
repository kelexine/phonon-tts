// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Streaming-safe text chunker that turns LLM token deltas into clean, speakable phrases.
//
// Design invariant: a boundary is only committed once the lookahead needed to judge it has
// arrived, so the emitted phrases are identical no matter how the upstream tokenizer happens to
// split the stream (`"3" "." "14"` behaves exactly like `"3.14"`).

use std::mem;

/// Minimum phrase length (in characters) before soft clause delimiters (`,` `;` `:`) trigger an emit.
const DEFAULT_SOFT_MIN_CHARS: usize = 48;

/// Hard cap on phrase length (in characters) when no punctuation boundary shows up.
const DEFAULT_MAX_CHARS: usize = 200;

const FENCE: &str = "```";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Abbreviations whose trailing period never ends a sentence.
const NON_TERMINAL_ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "gen", "col", "lt", "capt", "sgt",
    "rev", "hon", "vs", "fig", "approx", "dept", "inc", "ltd", "corp", "e.g", "i.e", "cf",
];

/// Abbreviations that only end a sentence when the next word is capitalised.
const AMBIGUOUS_ABBREVIATIONS: &[&str] = &["etc"];

/// Buffers streaming text deltas and emits speakable phrases on natural boundaries.
///
/// Beyond splitting, the chunker removes everything that should never be read aloud: fenced code
/// blocks, `<think>…</think>` reasoning, markdown markup, and emoji. Phrases without a single
/// letter or digit are dropped, so every emitted phrase is safe to hand to the TTS engine.
#[derive(Clone, Debug)]
pub struct TextChunker {
    buffer: String,
    filter: StreamFilter,
    soft_min_chars: usize,
    max_chars: usize,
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
            filter: StreamFilter::default(),
            soft_min_chars,
            max_chars: DEFAULT_MAX_CHARS,
        }
    }

    /// Override the hard per-phrase length cap (characters, minimum 1).
    #[must_use]
    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        self.max_chars = max_chars.max(1);
        self
    }

    /// Push a text delta and return any complete phrases ready for synthesis.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        let mut visible = String::new();
        self.filter.feed(delta, &mut visible);
        self.buffer.push_str(&visible);
        self.drain_ready(false)
    }

    /// End the stream: resolve every pending boundary and return all remaining phrases.
    ///
    /// The chunker is reset and can be reused for the next stream.
    pub fn finish(&mut self) -> Vec<String> {
        let mut tail = String::new();
        self.filter.finish(&mut tail);
        self.buffer.push_str(&tail);

        let mut out = self.drain_ready(true);
        let rest = mem::take(&mut self.buffer);
        if let Some(clean) = sanitize_for_speech(&rest) {
            out.push(clean);
        }
        out
    }

    /// Flush any remaining buffered text at the end of a stream as a single phrase.
    pub fn flush(&mut self) -> Option<String> {
        let parts = self.finish();
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" "))
        }
    }

    fn drain_ready(&mut self, finishing: bool) -> Vec<String> {
        let mut ready = Vec::new();
        while let Some(boundary) = self.next_boundary(finishing) {
            if boundary.resume == 0 {
                break; // defensive: a boundary must always consume input
            }
            let consumed: String = self.buffer.drain(..boundary.resume).collect();
            if let Some(clean) = sanitize_for_speech(&consumed[..boundary.end]) {
                ready.push(clean);
            }
        }
        ready
    }

    /// Find the first committed boundary in the buffer.
    ///
    /// Returns `None` when the next decision still needs lookahead that has not arrived yet
    /// (unless `finishing`, where end-of-input resolves every pending decision).
    fn next_boundary(&self, finishing: bool) -> Option<Boundary> {
        let text = self.buffer.as_str();
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();

        let byte_at = |idx: usize| chars.get(idx).map_or(text.len(), |&(b, _)| b);
        let skip_ws = |mut idx: usize| {
            while idx < n && chars[idx].1.is_whitespace() {
                idx += 1;
            }
            idx
        };
        let make = |end_idx: usize| Boundary {
            end: byte_at(end_idx),
            resume: byte_at(skip_ws(end_idx)),
        };

        let start = skip_ws(0);
        if start == n {
            return None;
        }

        let mut i = start;
        while i < n {
            if i - start >= self.max_chars {
                // No punctuation in sight: cut at the last whitespace (or mid-token as a last resort).
                let mut w = i;
                while w > start && !chars[w].1.is_whitespace() {
                    w -= 1;
                }
                return Some(make(if w > start { w } else { i }));
            }

            match chars[i].1 {
                '\n' => {
                    let mut j = i + 1;
                    while j < n && matches!(chars[j].1, ' ' | '\t' | '\r') {
                        j += 1;
                    }
                    if j == n {
                        return finishing.then(|| make(i));
                    }
                    if chars[j].1 == '\n'
                        || is_heading_line(&chars, start)
                        || ends_with_colon(&chars, start, i)
                        || starts_block(&chars, j)
                    {
                        return Some(make(i));
                    }
                    i = j; // soft wrap: the newline reads as a space
                    continue;
                }
                '.' | '!' | '?' | '…' | '。' | '！' | '？' => {
                    let mut run_end = i;
                    while run_end < n && is_terminator(chars[run_end].1) {
                        run_end += 1;
                    }
                    let mut after = run_end;
                    while after < n && is_closer(chars[after].1) {
                        after += 1;
                    }
                    let run = &chars[i..run_end];

                    if run.iter().any(|&(_, ch)| is_cjk_terminator(ch)) {
                        return Some(make(after));
                    }
                    if after == n {
                        return finishing.then(|| make(after));
                    }
                    if !chars[after].1.is_whitespace() {
                        i = after; // "3.14", "example.com", `."Hello`: not a boundary
                        continue;
                    }

                    let next_char = chars.get(skip_ws(after)).map(|&(_, ch)| ch);
                    let all_dots = run.iter().all(|&(_, ch)| ch == '.');

                    if run.iter().any(|&(_, ch)| ch == '…') || (all_dots && run.len() >= 3) {
                        // "Well... I think" continues; "Wait... What?" does not.
                        match next_char {
                            None => return finishing.then(|| make(after)),
                            Some(ch) if ch.is_lowercase() || ch.is_ascii_digit() => {
                                i = after;
                                continue;
                            }
                            Some(_) => return Some(make(after)),
                        }
                    }

                    if all_dots && run.len() == 1 {
                        let mut word_start = i;
                        while word_start > start && !chars[word_start - 1].1.is_whitespace() {
                            word_start -= 1;
                        }
                        let word: String = chars[word_start..i].iter().map(|&(_, ch)| ch).collect();
                        match classify_period(&word, word_start == start) {
                            PeriodKind::Terminal => {}
                            PeriodKind::NotTerminal => {
                                i = after;
                                continue;
                            }
                            PeriodKind::NeedsUppercase => match next_char {
                                None => return finishing.then(|| make(after)),
                                Some(ch) if ch.is_uppercase() => {}
                                Some(_) => {
                                    i = after;
                                    continue;
                                }
                            },
                        }
                    }
                    return Some(make(after));
                }
                ',' | ';' | ':' => {
                    if i + 1 >= n {
                        return None; // need the next character to rule out "1,000" and "12:30"
                    }
                    if chars[i + 1].1.is_whitespace() && i - start >= self.soft_min_chars {
                        return Some(make(i + 1));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }
}

/// Byte offsets of a committed boundary: text before `end` is the phrase, input up to `resume`
/// (the phrase plus trailing whitespace) is consumed.
#[derive(Clone, Copy, Debug)]
struct Boundary {
    end: usize,
    resume: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PeriodKind {
    Terminal,
    NotTerminal,
    NeedsUppercase,
}

fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？')
}

fn is_cjk_terminator(c: char) -> bool {
    matches!(c, '。' | '！' | '？')
}

fn is_closer(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | '”' | '’' | '»' | ')' | ']' | '}' | '*' | '_' | '`'
    )
}

fn ends_with_colon(chars: &[(usize, char)], start: usize, newline_idx: usize) -> bool {
    let mut k = newline_idx;
    while k > start && matches!(chars[k - 1].1, ' ' | '\t' | '\r') {
        k -= 1;
    }
    k > start && chars[k - 1].1 == ':'
}

/// True when the phrase starting at `start` is a markdown heading (`#`+ then whitespace).
fn is_heading_line(chars: &[(usize, char)], start: usize) -> bool {
    let mut k = start;
    while k < chars.len() && chars[k].1 == '#' {
        k += 1;
    }
    k > start && chars.get(k).is_some_and(|&(_, ch)| ch.is_whitespace())
}

/// True when the line beginning at `j` looks like a heading, quote, or list item.
fn starts_block(chars: &[(usize, char)], j: usize) -> bool {
    let next = chars.get(j + 1).map(|&(_, ch)| ch);
    match chars[j].1 {
        '#' | '>' => true,
        '-' | '*' | '+' | '•' => next.is_some_and(char::is_whitespace),
        d if d.is_ascii_digit() => {
            let mut k = j;
            while k < chars.len() && chars[k].1.is_ascii_digit() {
                k += 1;
            }
            matches!(chars.get(k).map(|&(_, ch)| ch), Some('.' | ')'))
                && chars.get(k + 1).is_some_and(|&(_, ch)| ch.is_whitespace())
        }
        _ => false,
    }
}

fn classify_period(word: &str, is_first_token: bool) -> PeriodKind {
    let word = word.trim_start_matches(|c: char| !c.is_alphanumeric());
    if word.is_empty() {
        return PeriodKind::Terminal;
    }
    // List markers such as "1." at the start of a phrase.
    if is_first_token && word.len() <= 3 && word.chars().all(|c| c.is_ascii_digit()) {
        return PeriodKind::NotTerminal;
    }
    // Single-letter initials such as "J." or "B.".
    let mut letters = word.chars();
    if let (Some(only), None) = (letters.next(), letters.next())
        && only.is_alphabetic()
    {
        return PeriodKind::NotTerminal;
    }

    let lower = word.to_lowercase();
    if NON_TERMINAL_ABBREVIATIONS.contains(&lower.as_str()) {
        PeriodKind::NotTerminal
    } else if AMBIGUOUS_ABBREVIATIONS.contains(&lower.as_str()) || is_dotted_initialism(&lower) {
        PeriodKind::NeedsUppercase
    } else {
        PeriodKind::Terminal
    }
}

/// Dotted initialisms like `u.s`, `a.m`, `p.m`, or `ph.d` (each segment 1-2 letters).
fn is_dotted_initialism(word: &str) -> bool {
    word.contains('.')
        && word.split('.').all(|seg| {
            !seg.is_empty() && seg.chars().count() <= 2 && seg.chars().all(char::is_alphabetic)
        })
}

// ---------------------------------------------------------------------------------------------
// Streaming filter: drops fenced code blocks and <think> reasoning before sentence detection.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum FilterMode {
    #[default]
    Normal,
    Fence,
    Think,
}

#[derive(Clone, Debug, Default)]
struct StreamFilter {
    mode: FilterMode,
    /// Trailing bytes that might be the start of a marker split across deltas.
    held: String,
}

impl StreamFilter {
    /// Consume `delta`, appending visible text to `out`. Entering or leaving a hidden region
    /// injects a paragraph break so surrounding sentences are never glued together.
    fn feed(&mut self, delta: &str, out: &mut String) {
        let mut input = mem::take(&mut self.held);
        input.push_str(delta);
        let mut rest: &str = &input;

        loop {
            match self.mode {
                FilterMode::Normal => match find_opening(rest) {
                    Some((pos, mode)) => {
                        out.push_str(&rest[..pos]);
                        out.push_str("\n\n");
                        rest = &rest[pos + opening_len(mode)..];
                        self.mode = mode;
                    }
                    None => {
                        let keep = partial_suffix_len(rest, &[FENCE, THINK_OPEN]);
                        let split = rest.len() - keep;
                        out.push_str(&rest[..split]);
                        self.held = rest[split..].to_string();
                        return;
                    }
                },
                FilterMode::Fence | FilterMode::Think => {
                    let closer = if self.mode == FilterMode::Fence {
                        FENCE
                    } else {
                        THINK_CLOSE
                    };
                    match rest.find(closer) {
                        Some(pos) => {
                            rest = &rest[pos + closer.len()..];
                            self.mode = FilterMode::Normal;
                            out.push_str("\n\n");
                        }
                        None => {
                            let keep = partial_suffix_len(rest, &[closer]);
                            self.held = rest[rest.len() - keep..].to_string();
                            return;
                        }
                    }
                }
            }
        }
    }

    /// End of stream: release a held partial marker (it was plain text) and reset state.
    fn finish(&mut self, out: &mut String) {
        if self.mode == FilterMode::Normal {
            out.push_str(&self.held);
        }
        self.held.clear();
        self.mode = FilterMode::Normal;
    }
}

fn find_opening(text: &str) -> Option<(usize, FilterMode)> {
    let fence = text.find(FENCE).map(|p| (p, FilterMode::Fence));
    let think = text.find(THINK_OPEN).map(|p| (p, FilterMode::Think));
    match (fence, think) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (a, b) => a.or(b),
    }
}

fn opening_len(mode: FilterMode) -> usize {
    match mode {
        FilterMode::Fence => FENCE.len(),
        FilterMode::Think => THINK_OPEN.len(),
        FilterMode::Normal => 0,
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of any (ASCII) marker.
fn partial_suffix_len(text: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for marker in markers {
        let max = (marker.len() - 1).min(text.len());
        for k in (best + 1..=max).rev() {
            if text.is_char_boundary(text.len() - k) && text.ends_with(&marker[..k]) {
                best = k;
                break;
            }
        }
    }
    best
}

// ---------------------------------------------------------------------------------------------
// Speech sanitizer: markdown, links, emoji.
// ---------------------------------------------------------------------------------------------

/// Convert raw (possibly markdown-laden) text into plain speakable text.
///
/// Returns `None` when nothing speakable (no letter or digit) remains.
#[must_use]
pub fn sanitize_for_speech(raw: &str) -> Option<String> {
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !is_horizontal_rule(line))
        .map(strip_block_prefix)
        .collect();

    let delinked = strip_markdown_links(&lines.join(" "));
    let cleaned = strip_inline_markup(&delinked);
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .chars()
        .any(char::is_alphanumeric)
        .then_some(collapsed)
}

fn is_horizontal_rule(line: &str) -> bool {
    let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    let Some(first) = compact.chars().next() else {
        return false;
    };
    compact.chars().count() >= 3
        && matches!(first, '-' | '*' | '_' | '=')
        && compact.chars().all(|c| c == first)
}

/// Strip heading hashes, blockquote markers, and bullet markers from the start of a line.
fn strip_block_prefix(line: &str) -> &str {
    let mut s = line;
    loop {
        let t = s.trim_start();
        if t.starts_with('#') {
            let after = t.trim_start_matches('#');
            if after.starts_with(char::is_whitespace) {
                s = after;
                continue;
            }
            return t.trim_end();
        }
        if let Some(rest) = t.strip_prefix('>') {
            s = rest;
            continue;
        }
        let mut it = t.chars();
        if let (Some(first), Some(second)) = (it.next(), it.next())
            && matches!(first, '-' | '*' | '+' | '•')
            && second.is_whitespace()
        {
            s = &t[first.len_utf8()..];
            continue;
        }
        return t.trim_end();
    }
}

/// Replace `[text](url)` and `![alt](url)` with just the visible text.
fn strip_markdown_links(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        let is_image = chars[i] == '!' && chars.get(i + 1) == Some(&'[');
        if chars[i] == '[' || is_image {
            let open = if is_image { i + 1 } else { i };
            if let Some(close) = chars[open + 1..]
                .iter()
                .position(|&c| c == ']')
                .map(|p| p + open + 1)
                && chars.get(close + 1) == Some(&'(')
                && let Some(end) = chars[close + 2..]
                    .iter()
                    .position(|&c| c == ')')
                    .map(|p| p + close + 2)
            {
                out.extend(&chars[open + 1..close]);
                i = end + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Drop emphasis markers, backticks, table pipes, and pictographs.
fn strip_inline_markup(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (idx, &c) in chars.iter().enumerate() {
        match c {
            '`' | '\u{200D}' | '\u{FE0E}' | '\u{FE0F}' => {}
            '_' | '|' => out.push(' '),
            '*' => {
                let prev_ws = idx == 0 || chars[idx - 1].is_whitespace();
                let next_ws = chars.get(idx + 1).is_none_or(|c| c.is_whitespace());
                if prev_ws && next_ws {
                    out.push('*');
                }
            }
            c if is_pictograph(c) => {}
            c => out.push(c),
        }
    }
    out
}

fn is_pictograph(c: char) -> bool {
    matches!(u32::from(c), 0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0x2B50 | 0x2B55)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run a token stream through a default chunker, flushing at the end.
    fn run(tokens: &[&str]) -> Vec<String> {
        let mut chunker = TextChunker::default();
        let mut out = Vec::new();
        for tok in tokens {
            out.extend(chunker.push(tok));
        }
        out.extend(chunker.finish());
        out
    }

    fn run_whole(text: &str) -> Vec<String> {
        run(&[text])
    }

    /// Split `text` into pieces of `size` characters (char-boundary safe).
    fn pieces(text: &str, size: usize) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        chars.chunks(size).map(|c| c.iter().collect()).collect()
    }

    // ---- preserved behaviour -------------------------------------------------------------

    #[test]
    fn splits_sentences_and_preserves_decimals() {
        let mut chunker = TextChunker::new(48);
        assert!(chunker.push("Pi is 3.14").is_empty());
        let out = chunker.push(" today. Next sentence!");
        assert_eq!(out, vec!["Pi is 3.14 today."]);
        // The final terminator waits for lookahead until more text (or the end) arrives.
        assert_eq!(chunker.flush(), Some("Next sentence!".to_string()));
        assert_eq!(chunker.flush(), None);
    }

    #[test]
    fn splits_long_clause_on_comma() {
        let mut chunker = TextChunker::new(20);
        let mut out = chunker.push("When the streaming model runs locally, it speaks fast.");
        out.extend(chunker.finish());
        assert_eq!(
            out,
            vec!["When the streaming model runs locally,", "it speaks fast."]
        );
    }

    // ---- bugs fixed in this revision -----------------------------------------------------

    #[test]
    fn decimal_split_across_tokens_stays_whole() {
        assert_eq!(
            run(&["Pi is 3", ".", "14 today."]),
            vec!["Pi is 3.14 today."]
        );
        assert_eq!(run(&["99", ".", "5%", " done."]), vec!["99.5% done."]);
    }

    #[test]
    fn ellipsis_never_yields_unspeakable_chunks() {
        assert_eq!(
            run_whole("Hmm... let me think."),
            vec!["Hmm... let me think."]
        );
        assert_eq!(run_whole("Wait... What?"), vec!["Wait...", "What?"]);
        assert!(run_whole("... ... ...").is_empty());
    }

    #[test]
    fn abbreviations_do_not_split() {
        assert_eq!(
            run_whole("Dr. Smith met Mr. Jones in the U.S. yesterday."),
            vec!["Dr. Smith met Mr. Jones in the U.S. yesterday."]
        );
        assert_eq!(
            run_whole("I live in the U.S. Then I left."),
            vec!["I live in the U.S.", "Then I left."]
        );
        assert_eq!(
            run_whole("Meet at 5 p.m. tomorrow."),
            vec!["Meet at 5 p.m. tomorrow."]
        );
        assert_eq!(
            run_whole("Use tools, e.g. a hammer."),
            vec!["Use tools, e.g. a hammer."]
        );
        assert_eq!(
            run_whole("Ask J. Smith about it."),
            vec!["Ask J. Smith about it."]
        );
    }

    #[test]
    fn etc_only_ends_a_sentence_before_a_capital() {
        assert_eq!(
            run_whole("We bought apples, pears, etc. Then we left."),
            vec!["We bought apples, pears, etc.", "Then we left."]
        );
        assert_eq!(
            run_whole("Bring apples, etc. and more."),
            vec!["Bring apples, etc. and more."]
        );
    }

    #[test]
    fn numbers_and_times_are_not_split_by_soft_delimiters() {
        let mut chunker = TextChunker::new(10);
        let mut out = chunker.push("The total cost was 1,000,000 dollars at 12:30 sharp.");
        out.extend(chunker.finish());
        assert_eq!(
            out,
            vec!["The total cost was 1,000,000 dollars at 12:30 sharp."]
        );
    }

    #[test]
    fn domain_names_and_file_names_are_not_split() {
        assert_eq!(
            run_whole("Visit example.com or node.js for details."),
            vec!["Visit example.com or node.js for details."]
        );
        assert_eq!(
            run_whole("Open main.rs. Then build."),
            vec!["Open main.rs.", "Then build."]
        );
    }

    #[test]
    fn closing_quotes_and_brackets_stay_with_their_sentence() {
        assert_eq!(
            run_whole("He said \"stop.\" Then he left."),
            vec!["He said \"stop.\"", "Then he left."]
        );
        assert_eq!(
            run_whole("(See above.) Then continue."),
            vec!["(See above.)", "Then continue."]
        );
        assert_eq!(run_whole("Really?! Yes."), vec!["Really?!", "Yes."]);
    }

    #[test]
    fn fenced_code_is_not_spoken() {
        assert_eq!(
            run_whole("Try this:\n```rust\nfn main() {}\n```\nThat is all."),
            vec!["Try this:", "That is all."]
        );
    }

    #[test]
    fn unclosed_fence_is_dropped_and_does_not_leak_into_the_next_stream() {
        let mut chunker = TextChunker::default();
        let mut out = chunker.push("Before. ```rust\nfn main() {");
        out.extend(chunker.finish());
        assert_eq!(out, vec!["Before."]);
        let mut next = chunker.push("Fresh start.");
        next.extend(chunker.finish());
        assert_eq!(next, vec!["Fresh start."]);
    }

    #[test]
    fn think_blocks_are_not_spoken() {
        assert_eq!(
            run_whole("<think>secret plan. step two.</think>Hello there."),
            vec!["Hello there."]
        );
    }

    #[test]
    fn markers_split_across_deltas_are_still_detected() {
        let toks = [
            "Hi. ``",
            "`py\ncode()\n``",
            "` Bye. <thi",
            "nk>x</thi",
            "nk>Done.",
        ];
        assert_eq!(run(&toks), vec!["Hi.", "Bye.", "Done."]);
    }

    #[test]
    fn a_lone_angle_bracket_or_backtick_at_the_end_is_not_lost() {
        assert_eq!(run(&["x <", " y."]), vec!["x < y."]);
        assert_eq!(run(&["use `", "ls` now."]), vec!["use ls now."]);
        assert_eq!(run_whole("a <"), vec!["a <"]);
    }

    #[test]
    fn lists_headings_and_paragraphs_become_separate_phrases() {
        assert_eq!(
            run_whole("1. Buy milk\n2. Buy eggs"),
            vec!["1. Buy milk", "2. Buy eggs"]
        );
        assert_eq!(run_whole("- one\n- two"), vec!["one", "two"]);
        assert_eq!(
            run_whole("# Title\nBody text."),
            vec!["Title", "Body text."]
        );
        assert_eq!(
            run_whole("Title\n\nBody text."),
            vec!["Title", "Body text."]
        );
        assert_eq!(
            run_whole("Here are options:\nalpha beta"),
            vec!["Here are options:", "alpha beta"]
        );
    }

    #[test]
    fn hard_wrapped_prose_is_rejoined() {
        assert_eq!(
            run_whole("Streaming speech is fun to\nbuild and easy to test."),
            vec!["Streaming speech is fun to build and easy to test."]
        );
    }

    #[test]
    fn markdown_and_emoji_are_stripped() {
        assert_eq!(
            run_whole("**Bold** and _italic_ with `code` and [a link](http://x.com/a.b)."),
            vec!["Bold and italic with code and a link."]
        );
        assert_eq!(
            run_whole("Great job 🎉 everyone."),
            vec!["Great job everyone."]
        );
        assert!(run_whole("🎉🎉").is_empty());
        assert!(run_whole("---\n***\n___").is_empty());
    }

    #[test]
    fn cjk_terminators_split_without_whitespace() {
        assert_eq!(run_whole("你好。再见！"), vec!["你好。", "再见！"]);
    }

    #[test]
    fn hard_cap_splits_on_whitespace_and_never_inside_a_word() {
        let text = "word ".repeat(100);
        let mut chunker = TextChunker::default().with_max_chars(50);
        let mut out = chunker.push(&text);
        out.extend(chunker.finish());
        assert!(out.len() > 5);
        assert!(out.iter().all(|c| c.chars().count() <= 50), "{out:?}");
        assert!(
            out.iter().all(|c| c.split(' ').all(|w| w == "word")),
            "{out:?}"
        );
        let rejoined = out.join(" ");
        assert_eq!(rejoined.split(' ').count(), 100);
    }

    #[test]
    fn hard_cap_handles_multibyte_text_without_whitespace() {
        let text = "é".repeat(300);
        let mut chunker = TextChunker::default().with_max_chars(64);
        let mut out = chunker.push(&text);
        out.extend(chunker.finish());
        assert_eq!(out.iter().map(|c| c.chars().count()).sum::<usize>(), 300);
        assert!(out.iter().all(|c| c.chars().count() <= 64));
    }

    // ---- the key invariant ---------------------------------------------------------------

    #[test]
    fn output_is_independent_of_how_the_stream_is_tokenized() {
        let long = "word ".repeat(80);
        let corpus = [
            "Hello kelexine. The system is running at 99.5% efficiency! Ready for commands",
            "Dr. Smith met Mr. Jones in the U.S. yesterday. They discussed e.g. budgets, etc. Then they left.",
            "Pi is 3.14, e is 2.718. The total was 1,000,000 dollars at 12:30 sharp.",
            "He said \"stop.\" Then (quietly) he left... and never came back. Why? Nobody knows!",
            "# Plan\n1. Buy milk\n2. Buy eggs\n\nThen:\n- cook\n- eat\n\nDone.",
            "Intro.\n```rust\nfn main() { println!(\"hi.\"); }\n```\nOutro with `inline code` and **bold**.",
            "<think>hidden. thoughts.</think>Visible answer. Visit example.com now.",
            "你好。再见！ Mixed café text, naïve résumé, and emoji 🎉 inside.",
            long.as_str(),
        ];
        for text in corpus {
            let reference = run_whole(text);
            for size in [1, 2, 3, 5, 7, 16] {
                let toks = pieces(text, size);
                let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
                assert_eq!(run(&refs), reference, "size {size} diverged for {text:?}");
            }
            let words: Vec<String> = text.split_inclusive(' ').map(str::to_string).collect();
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            assert_eq!(run(&refs), reference, "word split diverged for {text:?}");
        }
    }

    #[test]
    fn every_emitted_phrase_is_speakable() {
        let nasty = "... — 🎉 *** ``` ``` <think></think> | | - \n\n 1. \n ?!?! ... ok.";
        for size in [1, 4, 100] {
            let toks = pieces(nasty, size);
            let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
            for phrase in run(&refs) {
                assert!(
                    phrase.chars().any(char::is_alphanumeric),
                    "unspeakable: {phrase:?}"
                );
            }
        }
    }

    #[test]
    fn sanitize_returns_none_for_unspeakable_input() {
        assert_eq!(sanitize_for_speech("   "), None);
        assert_eq!(sanitize_for_speech("..."), None);
        assert_eq!(sanitize_for_speech("- "), None);
        assert_eq!(sanitize_for_speech("ok."), Some("ok.".to_string()));
    }
}
