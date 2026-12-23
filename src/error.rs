// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Library error types for phonon-tts.

use thiserror::Error;

/// Unified error type returned by `phonon_tts` library APIs.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying `ptts` inference or checkpoint error.
    #[error("tts engine error: {0}")]
    Ptts(#[from] ptts::Error),

    /// Invalid configuration or request parameters.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Requested file or resource was not found (e.g. HTTP 404).
    #[error("not found: {0}")]
    NotFound(String),

    /// Audio playback device or stream error.
    #[error("audio playback error: {0}")]
    Playback(String),

    /// HTTP or WebSocket server error.
    #[error("server error: {0}")]
    Server(String),

    /// I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `phonon_tts`.
pub type Result<T> = std::result::Result<T, Error>;
