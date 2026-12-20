// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: OpenAI /v1/audio/transcriptions and WebSocket /ws/stt endpoints backed by Moonshine STT.

use axum::Json;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;

use crate::capture::decode_audio_to_mono;
use crate::server::AppState;
use crate::stt::SttEngine;

#[derive(Serialize)]
struct TranscriptionJson {
    text: String,
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum WsSttEvent {
    Ready { sample_rate: u32 },
    Partial { text: String },
    Final { text: String },
    Error { message: String },
}

/// `POST /v1/audio/transcriptions` (OpenAI-compatible multipart/form-data).
pub async fn create_transcription(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let Some(stt) = state.stt.clone() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error":{"message":"STT engine not loaded"}})),
        )
            .into_response();
    };

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut file_ext: Option<String> = None;
    let mut response_format = "json".to_string();

    while let Some(field) = match multipart.next_field().await {
        Ok(next) => next,
        Err(err) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(serde_json::json!({"error":{"message": format!("multipart upload error: {err}")}})),
            )
                .into_response();
        }
    } {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            file_ext = field
                .file_name()
                .and_then(|f| std::path::Path::new(f).extension())
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            if let Ok(bytes) = field.bytes().await {
                file_bytes = Some(bytes.to_vec());
            }
        } else if name == "response_format"
            && let Ok(text) = field.text().await
        {
            response_format = text.trim().to_ascii_lowercase();
        }
    }

    let Some(bytes) = file_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error":{"message":"missing multipart 'file' field"}})),
        )
            .into_response();
    };

    let target_rate = stt.sample_rate();
    let result = tokio::task::spawn_blocking(move || -> crate::Result<String> {
        let samples = decode_audio_to_mono(bytes, file_ext.as_deref(), target_rate)?;
        stt.transcribe_pcm_16k(&samples)
    })
    .await;

    match result {
        Ok(Ok(text)) if response_format == "text" => (StatusCode::OK, text).into_response(),
        Ok(Ok(text)) => (StatusCode::OK, Json(TranscriptionJson { text })).into_response(),
        Ok(Err(err)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error":{"message": err.to_string()}})),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error":{"message": format!("stt task failed: {err}")}})),
        )
            .into_response(),
    }
}

/// `GET /ws/stt` (streaming 16 kHz i16 LE PCM binary frames in -> partial/final transcripts out).
pub async fn ws_stt(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_stt_socket(socket, state.stt))
}

async fn handle_stt_socket(socket: WebSocket, stt: Option<SttEngine>) {
    let (mut sender, mut receiver) = socket.split();
    let Some(stt) = stt else {
        let evt = serde_json::to_string(&WsSttEvent::Error {
            message: "STT engine not loaded".into(),
        })
        .unwrap_or_default();
        let _ = sender.send(Message::Text(evt.into())).await;
        return;
    };

    let ready = serde_json::to_string(&WsSttEvent::Ready {
        sample_rate: stt.sample_rate(),
    })
    .unwrap_or_default();
    if sender.send(Message::Text(ready.into())).await.is_err() {
        return;
    }

    let mut pcm_buf: Vec<f32> = Vec::new();
    let mut carry_byte: Option<u8> = None;
    let partial_step = stt.sample_rate() as usize; // emit partial roughly every 1s of new audio
    let max_window_samples = stt.sample_rate() as usize * 20; // cap rolling buffer at 20s
    let mut samples_since_partial = 0usize;

    while let Some(Ok(msg)) = receiver.next().await {
        match msg {
            Message::Binary(bytes) => {
                let appended = decode_pcm_i16_le_chunk(&bytes, &mut carry_byte, &mut pcm_buf);
                samples_since_partial += appended;
                if pcm_buf.len() > max_window_samples {
                    let excess = pcm_buf.len() - max_window_samples;
                    pcm_buf.drain(..excess);
                }
                if samples_since_partial >= partial_step {
                    samples_since_partial = 0;
                    if let Ok(text) = run_stt(&stt, pcm_buf.clone()).await {
                        let evt = serde_json::to_string(&WsSttEvent::Partial { text })
                            .unwrap_or_default();
                        if sender.send(Message::Text(evt.into())).await.is_err() {
                            return;
                        }
                    }
                }
            }
            Message::Text(raw) => {
                if is_flush_command(&raw) && !pcm_buf.is_empty() {
                    let samples = std::mem::take(&mut pcm_buf);
                    carry_byte = None;
                    samples_since_partial = 0;
                    let text = run_stt(&stt, samples).await.unwrap_or_default();
                    let evt =
                        serde_json::to_string(&WsSttEvent::Final { text }).unwrap_or_default();
                    if sender.send(Message::Text(evt.into())).await.is_err() {
                        return;
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    if !pcm_buf.is_empty()
        && let Ok(text) = run_stt(&stt, pcm_buf).await
    {
        let evt = serde_json::to_string(&WsSttEvent::Final { text }).unwrap_or_default();
        let _ = sender.send(Message::Text(evt.into())).await;
    }
}

/// Append little-endian `i16` PCM samples to `out`, carrying any trailing odd byte across frames.
fn decode_pcm_i16_le_chunk(bytes: &[u8], carry: &mut Option<u8>, out: &mut Vec<f32>) -> usize {
    let mut slice = bytes;
    let mut pushed = 0usize;
    if let Some(prev) = carry.take() {
        if let Some((&next, rest)) = slice.split_first() {
            out.push(f32::from(i16::from_le_bytes([prev, next])) / f32::from(i16::MAX));
            pushed += 1;
            slice = rest;
        } else {
            *carry = Some(prev);
            return 0;
        }
    }
    let (pairs, rem) = slice.as_chunks::<2>();
    for &ch in pairs {
        out.push(f32::from(i16::from_le_bytes(ch)) / f32::from(i16::MAX));
        pushed += 1;
    }
    if let Some(&last) = rem.first() {
        *carry = Some(last);
    }
    pushed
}

fn is_flush_command(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("flush") {
        return true;
    }
    serde_json::from_str::<serde_json::Value>(trimmed)
        .ok()
        .and_then(|v| v.get("flush").and_then(serde_json::Value::as_bool))
        .unwrap_or(false)
}

async fn run_stt(stt: &SttEngine, samples: Vec<f32>) -> crate::Result<String> {
    let engine = stt.clone();
    tokio::task::spawn_blocking(move || engine.transcribe_pcm_16k(&samples))
        .await
        .map_err(|e| crate::Error::Server(format!("stt task failed: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carries_odd_byte_across_binary_frames() {
        let s1 = 1000_i16.to_le_bytes();
        let s2 = (-2000_i16).to_le_bytes();
        let mut carry = None;
        let mut out = Vec::new();
        assert_eq!(
            decode_pcm_i16_le_chunk(&[s1[0], s1[1], s2[0]], &mut carry, &mut out),
            1
        );
        assert_eq!(carry, Some(s2[0]));
        assert_eq!(decode_pcm_i16_le_chunk(&[s2[1]], &mut carry, &mut out), 1);
        assert_eq!(carry, None);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 1000.0 / 32767.0).abs() < 1e-6);
    }

    #[test]
    fn matches_only_exact_flush_commands() {
        assert!(is_flush_command("flush"));
        assert!(is_flush_command("  FLUSH "));
        assert!(is_flush_command(r#"{"flush": true}"#));
        assert!(!is_flush_command(r#"{"flush": false}"#));
        assert!(!is_flush_command("please do not flush this sentence"));
    }
}
