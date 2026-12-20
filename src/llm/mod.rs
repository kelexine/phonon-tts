// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Pure (I/O-free) helpers for talking to OpenAI-compatible streaming chat endpoints.

pub mod sse;

pub use sse::{SseEvent, SseLineBuffer, parse_chat_line};
