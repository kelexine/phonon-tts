// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Pure (I/O-free) helpers for talking to OpenAI-compatible streaming chat endpoints.

pub mod sse;
pub mod think_style;

pub use sse::{SseEvent, SseLineBuffer, parse_chat_line};
pub use think_style::{STYLE_RESET, ThinkStyler};
