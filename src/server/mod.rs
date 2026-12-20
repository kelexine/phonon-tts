// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Axum HTTP (OpenAI-compatible TTS + STT) + WebSocket streaming server.

pub mod openai;
#[cfg(feature = "stt")]
pub mod transcribe;
pub mod ws;

use std::net::SocketAddr;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};

/// Maximum HTTP upload size accepted by `/v1/audio/transcriptions` (`64 MiB`).
const MAX_UPLOAD_BYTES: usize = 64 * 1024 * 1024;

use crate::engine::TtsEngine;
use crate::error::{Error, Result};
#[cfg(feature = "stt")]
use crate::stt::SttEngine;

/// Shared application state for HTTP and WebSocket handlers.
#[derive(Clone)]
pub struct AppState {
    /// Loaded TTS engine.
    pub engine: TtsEngine,
    /// Optional loaded Moonshine STT engine.
    #[cfg(feature = "stt")]
    pub stt: Option<SttEngine>,
}

/// Configuration for the HTTP + WebSocket server.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Bind host address.
    pub host: String,
    /// Bind TCP port.
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

/// Build the Axum router with OpenAI-compatible TTS/STT and WebSocket routes.
pub fn router(engine: TtsEngine, #[cfg(feature = "stt")] stt: Option<SttEngine>) -> Router {
    let state = AppState {
        engine,
        #[cfg(feature = "stt")]
        stt,
    };
    let app = Router::new()
        .route("/health", get(openai::health))
        .route("/v1/models", get(openai::list_models))
        .route("/v1/voices", get(openai::list_voices))
        .route("/v1/audio/speech", post(openai::create_speech))
        .route("/ws/tts", get(ws::ws_tts));

    #[cfg(feature = "stt")]
    let app = app
        .route(
            "/v1/audio/transcriptions",
            post(transcribe::create_transcription).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/ws/stt", get(transcribe::ws_stt));

    app.with_state(state)
}

/// Serve the HTTP + WebSocket server until Ctrl+C.
pub async fn serve(
    engine: TtsEngine,
    #[cfg(feature = "stt")] stt: Option<SttEngine>,
    config: ServerConfig,
) -> Result<()> {
    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .map_err(|e| Error::InvalidArgument(format!("invalid bind address: {e}")))?;

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, "listening for OpenAI HTTP and WebSocket TTS/STT requests");

    #[cfg(feature = "stt")]
    let app = router(engine, stt);
    #[cfg(not(feature = "stt"))]
    let app = router(engine);

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| Error::Server(format!("server exited with error: {e}")))?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown signal received");
}
