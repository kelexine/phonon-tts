// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Integration test replaying a realistic LLM SSE stream through the voice-chat text path.

use phonon_tts::engine::TextChunker;
use phonon_tts::llm::{SseEvent, SseLineBuffer, parse_chat_line};

/// Build an OpenAI-style SSE body whose deltas split text at token-like boundaries.
fn sse_body(deltas: &[&str]) -> Vec<u8> {
    let mut body = String::new();
    body.push_str("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n");
    body.push_str(": keep-alive\n\n");
    for delta in deltas {
        let payload = serde_json::json!({"choices":[{"delta":{"content": delta}}]});
        body.push_str(&format!("data: {payload}\r\n\r\n"));
    }
    body.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
    body.push_str("data: [DONE]\n\n");
    body.into_bytes()
}

/// Mirror of the `voice-chat` text path: bytes -> SSE lines -> deltas -> spoken phrases.
fn phrases_from_network_chunks(chunks: &[&[u8]]) -> Vec<String> {
    let mut lines = SseLineBuffer::default();
    let mut chunker = TextChunker::default();
    let mut phrases = Vec::new();

    'stream: for chunk in chunks {
        for line in lines.push(chunk) {
            match parse_chat_line(&line) {
                SseEvent::Delta(delta) => phrases.extend(chunker.push(&delta)),
                SseEvent::Done => break 'stream,
                SseEvent::Ignore => {}
            }
        }
    }
    phrases.extend(chunker.finish());
    phrases
}

const DELTAS: &[&str] = &[
    "Sure",
    ",",
    " kelexine",
    ".",
    " Pi",
    " is",
    " 3",
    ".",
    "14",
    ".",
    " Dr",
    ".",
    " Smith",
    " agrees",
    "!",
    " ",
    "Here",
    "'s",
    " code",
    ":\n",
    "```",
    "rust",
    "\nfn main() {}\n",
    "```",
    "\n",
    "Café",
    " time",
    " 🎉",
    "...",
    " Done",
    ".",
];

const EXPECTED: &[&str] = &[
    "Sure, kelexine.",
    "Pi is 3.14.",
    "Dr. Smith agrees!",
    "Here's code:",
    "Café time ...",
    "Done.",
];

#[test]
fn whole_body_in_one_network_chunk() {
    let body = sse_body(DELTAS);
    assert_eq!(phrases_from_network_chunks(&[&body]), EXPECTED);
}

#[test]
fn result_is_identical_for_every_network_split_point() {
    let body = sse_body(DELTAS);
    for cut in 0..=body.len() {
        let (a, b) = body.split_at(cut);
        assert_eq!(
            phrases_from_network_chunks(&[a, b]),
            EXPECTED,
            "split at byte {cut}"
        );
    }
}

#[test]
fn byte_at_a_time_delivery_matches() {
    let body = sse_body(DELTAS);
    let chunks: Vec<&[u8]> = body.chunks(1).collect();
    assert_eq!(phrases_from_network_chunks(&chunks), EXPECTED);
}

#[test]
fn every_phrase_is_safe_to_hand_to_the_tts_engine() {
    let body = sse_body(&["...", " —", " 🎉", "\n\n", "---", "\n", "ok", "."]);
    for phrase in phrases_from_network_chunks(&[&body]) {
        assert!(phrase.chars().any(char::is_alphanumeric), "{phrase:?}");
    }
}
