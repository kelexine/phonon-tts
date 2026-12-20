// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Byte-safe Server-Sent-Events line splitting and OpenAI-compatible delta parsing.

use serde::Deserialize;

/// Incremental line splitter for an SSE byte stream.
///
/// Network chunks can end in the middle of a multi-byte UTF-8 character. Decoding each chunk on
/// its own would replace the split character with U+FFFD, so bytes are buffered and only
/// complete lines are decoded.
#[derive(Debug, Default)]
pub struct SseLineBuffer {
    buf: Vec<u8>,
}

impl SseLineBuffer {
    /// Feed raw bytes and return every line completed by them (without `\n` / `\r\n`).
    pub fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop(); // '\n'
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            lines.push(String::from_utf8_lossy(&line).into_owned());
        }
        lines
    }

    /// Return the trailing partial line at end of stream, if any.
    pub fn finish(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let rest = String::from_utf8_lossy(&self.buf)
            .trim_end_matches('\r')
            .to_string();
        self.buf.clear();
        Some(rest)
    }
}

/// One interpreted line of an OpenAI-compatible streaming chat response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SseEvent {
    /// A piece of assistant text.
    Delta(String),
    /// The `[DONE]` sentinel.
    Done,
    /// Comments, keep-alives, role-only or usage chunks, and anything unparseable.
    Ignore,
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    #[serde(default)]
    delta: ChatDelta,
}

#[derive(Default, Deserialize)]
struct ChatDelta {
    #[serde(default)]
    content: Option<String>,
}

/// Interpret one SSE line from a `/v1/chat/completions` stream.
///
/// Accepts both `data: {...}` and `data:{...}` (the spec allows omitting the space).
#[must_use]
pub fn parse_chat_line(line: &str) -> SseEvent {
    let Some(data) = line.strip_prefix("data:") else {
        return SseEvent::Ignore;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return SseEvent::Done;
    }
    let Ok(chunk) = serde_json::from_str::<ChatChunk>(data) else {
        return SseEvent::Ignore;
    };
    match chunk
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.delta.content)
    {
        Some(text) if !text.is_empty() => SseEvent::Delta(text),
        _ => SseEvent::Ignore,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta_line(content: &str) -> String {
        format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"content":content}}]})
        )
    }

    #[test]
    fn parses_deltas_with_and_without_the_optional_space() {
        assert_eq!(
            parse_chat_line(r#"data: {"choices":[{"delta":{"content":"Hi"}}]}"#),
            SseEvent::Delta("Hi".into())
        );
        assert_eq!(
            parse_chat_line(r#"data:{"choices":[{"delta":{"content":"Hi"}}]}"#),
            SseEvent::Delta("Hi".into())
        );
    }

    #[test]
    fn recognises_done_and_ignores_noise() {
        assert_eq!(parse_chat_line("data: [DONE]"), SseEvent::Done);
        assert_eq!(parse_chat_line("data:[DONE]"), SseEvent::Done);
        assert_eq!(parse_chat_line(": keep-alive"), SseEvent::Ignore);
        assert_eq!(parse_chat_line("event: ping"), SseEvent::Ignore);
        assert_eq!(parse_chat_line("data: not json"), SseEvent::Ignore);
        assert_eq!(parse_chat_line(""), SseEvent::Ignore);
    }

    #[test]
    fn ignores_role_only_empty_and_usage_chunks() {
        let role = r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#;
        let empty = r#"data: {"choices":[{"delta":{"content":""}}]}"#;
        let null = r#"data: {"choices":[{"delta":{"content":null}}]}"#;
        let usage = r#"data: {"choices":[],"usage":{"total_tokens":5}}"#;
        let finish = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
        for line in [role, empty, null, usage, finish] {
            assert_eq!(parse_chat_line(line), SseEvent::Ignore, "{line}");
        }
    }

    #[test]
    fn handles_crlf_line_endings() {
        let mut buf = SseLineBuffer::default();
        let lines = buf.push(b"data: [DONE]\r\n\r\n");
        assert_eq!(lines, vec!["data: [DONE]".to_string(), String::new()]);
    }

    #[test]
    fn multibyte_characters_survive_every_possible_split_point() {
        let stream = delta_line("café — 🎉 naïve").into_bytes();
        for cut in 0..=stream.len() {
            let mut buf = SseLineBuffer::default();
            let mut lines = buf.push(&stream[..cut]);
            lines.extend(buf.push(&stream[cut..]));
            let deltas: Vec<String> = lines
                .iter()
                .filter_map(|l| match parse_chat_line(l) {
                    SseEvent::Delta(d) => Some(d),
                    _ => None,
                })
                .collect();
            assert_eq!(deltas, vec!["café — 🎉 naïve".to_string()], "cut at {cut}");
        }
    }

    #[test]
    fn byte_at_a_time_delivery_yields_the_same_lines_as_whole_delivery() {
        let stream =
            format!("{}{}data: [DONE]\n\n", delta_line("é"), delta_line("🎉")).into_bytes();
        let whole = SseLineBuffer::default().push(&stream);
        let mut buf = SseLineBuffer::default();
        let mut piecemeal = Vec::new();
        for b in &stream {
            piecemeal.extend(buf.push(std::slice::from_ref(b)));
        }
        assert_eq!(piecemeal, whole);
    }

    #[test]
    fn partial_line_is_retained_until_finished() {
        let mut buf = SseLineBuffer::default();
        assert!(buf.push(b"data: [DO").is_empty());
        assert_eq!(buf.finish(), Some("data: [DO".to_string()));
        assert_eq!(buf.finish(), None);
    }
}
