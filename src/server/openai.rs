// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: OpenAI-compatible /v1/audio/speech, /v1/models, /v1/voices, and /health endpoints.

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

use crate::config::BUILTIN_VOICES;
use crate::engine::{SynthesisRequest, encode_wav_bytes, pcm_f32_to_i16_le};
use crate::server::AppState;

/// OpenAI `/v1/audio/speech` request payload.
#[derive(Debug, Deserialize)]
pub struct SpeechApiRequest {
    /// Model identifier (accepted for OpenAI client compatibility).
    #[serde(default)]
    pub model: Option<String>,
    /// Input text to synthesize.
    pub input: String,
    /// Target voice name or checkpoint ID.
    #[serde(default)]
    pub voice: Option<String>,
    /// Output audio format: `"wav"` (default) or `"pcm"`.
    #[serde(default)]
    pub response_format: Option<String>,
}

#[derive(Serialize)]
pub struct HealthResponse {
    status: &'static str,
    sample_rate: u32,
    voices: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VoiceInfo {
    name: String,
    id: String,
    gender: &'static str,
}

/// Build API voice entries from the voices actually registered in the loaded engine.
#[must_use]
pub fn build_voice_list(registered: &[String]) -> Vec<VoiceInfo> {
    let mut out = Vec::new();
    let mut matched_ids = std::collections::HashSet::new();

    for &(name, id, gender) in BUILTIN_VOICES {
        if registered.iter().any(|v| v == id || v == name) {
            out.push(VoiceInfo {
                name: name.to_string(),
                id: id.to_string(),
                gender,
            });
            matched_ids.insert(name);
            matched_ids.insert(id);
        }
    }

    for voice in registered {
        if !matched_ids.contains(voice.as_str()) {
            out.push(VoiceInfo {
                name: voice.clone(),
                id: voice.clone(),
                gender: "unknown",
            });
        }
    }

    out
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
}

/// `GET /health`
pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        sample_rate: state.engine.sample_rate(),
        voices: state.engine.voices().len(),
    })
}

/// `GET /v1/models`
pub async fn list_models(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.engine.model_id(),
            "object": "model",
            "owned_by": "gradium"
        }]
    }))
}

/// `GET /v1/voices`
pub async fn list_voices(State(state): State<AppState>) -> Json<Vec<VoiceInfo>> {
    Json(build_voice_list(&state.engine.voices()))
}

/// `POST /v1/audio/speech`
pub async fn create_speech(
    State(state): State<AppState>,
    Json(payload): Json<SpeechApiRequest>,
) -> Response {
    if payload.input.trim().is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "input text must not be empty");
    }

    let format = payload
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .to_ascii_lowercase();
    if format != "wav" && format != "pcm" {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("unsupported response_format '{format}'; supported: wav, pcm"),
        );
    }

    let mut req = SynthesisRequest::new(payload.input);
    if let Some(voice) = payload.voice {
        req = req.with_voice(voice);
    }

    let engine = state.engine.clone();
    let result = tokio::task::spawn_blocking(move || engine.synthesize(&req)).await;

    match result {
        Ok(Ok(samples)) => build_audio_response(&samples, state.engine.sample_rate(), &format),
        Ok(Err(err)) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
        Err(err) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("inference task failed: {err}"),
        ),
    }
}

fn build_audio_response(samples: &[f32], sample_rate: u32, format: &str) -> Response {
    let (bytes, content_type) = match format {
        "pcm" => (pcm_f32_to_i16_le(samples), "audio/pcm"),
        _ => (encode_wav_bytes(samples, sample_rate), "audio/wav"),
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn api_error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = Json(ErrorBody {
        error: ErrorDetail {
            message: message.into(),
        },
    });
    (status, body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_voice_list_maps_builtins_without_duplicates() {
        let registered = vec![
            "Tilly".to_string(),
            "4rdlkbxRv4m3UQTW.ba7a5a45@300".to_string(),
        ];
        let voices = build_voice_list(&registered);
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].name, "Tilly");
        assert_eq!(voices[0].id, "4rdlkbxRv4m3UQTW.ba7a5a45@300");
        assert_eq!(voices[0].gender, "female");
    }

    #[test]
    fn build_voice_list_preserves_open_voice_default() {
        let registered = vec!["default".to_string()];
        let voices = build_voice_list(&registered);
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].name, "default");
        assert_eq!(voices[0].id, "default");
        assert_eq!(voices[0].gender, "unknown");
    }
}
