// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: OpenAI /v1/audio/transcriptions and WebSocket /ws/stt endpoints backed by Moonshine STT.

use std::collections::VecDeque;

use axum::Json;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use tokio::task::JoinHandle;

use crate::capture::decode_audio_to_mono;
use crate::capture::split::find_segment_split;
use crate::server::AppState;
use crate::stt::SttEngine;

const MAX_SEGMENT_SECS: usize = 20;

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
    Flushed,
    Error { message: String },
}

/// Work queued behind the running STT job, processed strictly in order.
enum Pending {
    /// A finished segment to transcribe and report as a `final` event.
    Final(Vec<f32>),
    /// Acknowledge a `flush` command once every earlier `final` has been sent.
    FlushDone,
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
                err.status(),
                Json(serde_json::json!({"error":{"message": err.body_text()}})),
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

/// `GET /ws/stt`: stream 16 kHz mono `i16` LE PCM as binary frames, receive JSON events.
///
/// Events: `ready` (once), `partial` (rolling hypothesis for the open segment), `final` (one per
/// finished segment), `flushed` (acknowledges a `flush` command) and `error`.
///
/// Audio is cut into segments of at most 20 s at quiet points and every segment gets its own
/// `final`, so clients should join `final` texts with a space. Send `flush` (or
/// `{"flush": true}`) to finish the open segment: every `final` owed for audio sent before the
/// command arrives first, then exactly one `flushed`, even if there was nothing left to flush.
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

    let sample_rate = stt.sample_rate();
    let max_segment_samples = sample_rate as usize * MAX_SEGMENT_SECS;
    let partial_step = sample_rate as usize; // emit partial roughly every 1s of new audio

    let mut pcm_buf: Vec<f32> = Vec::new();
    let mut carry_byte: Option<u8> = None;
    let mut samples_since_partial = 0usize;
    let mut generation = 0u64;
    let mut pending: VecDeque<Pending> = VecDeque::new();
    let mut active_job: Option<(JobKind, JoinHandle<crate::Result<String>>)> = None;

    loop {
        if active_job.is_none() {
            match pending.pop_front() {
                Some(Pending::Final(seg)) => {
                    active_job = Some((JobKind::Final, spawn_stt(&stt, seg)));
                }
                Some(Pending::FlushDone) => {
                    if !send_event(&mut sender, &WsSttEvent::Flushed).await {
                        return;
                    }
                    continue;
                }
                None if samples_since_partial >= partial_step && !pcm_buf.is_empty() => {
                    samples_since_partial = 0;
                    active_job = Some((
                        JobKind::Partial { generation },
                        spawn_stt(&stt, pcm_buf.clone()),
                    ));
                }
                None => {}
            }
        }

        tokio::select! {
            maybe_msg = receiver.next() => {
                let Some(Ok(msg)) = maybe_msg else {
                    break;
                };
                match msg {
                    Message::Binary(bytes) => {
                        let appended =
                            decode_pcm_i16_le_chunk(&bytes, &mut carry_byte, &mut pcm_buf);
                        samples_since_partial += appended;
                        if drain_full_segments(
                            &mut pcm_buf,
                            sample_rate,
                            max_segment_samples,
                            &mut pending,
                        ) {
                            generation += 1;
                            samples_since_partial = 0;
                        }
                    }
                    Message::Text(raw) => {
                        if is_flush_command(&raw) {
                            enqueue_flush(&mut pcm_buf, &mut pending);
                            carry_byte = None;
                            samples_since_partial = 0;
                            generation += 1;
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            res = poll_active_job(&mut active_job), if active_job.is_some() => {
                if let Some((kind, result)) = res
                    && !emit_job_event(&mut sender, kind, generation, result).await
                {
                    return;
                }
            }
        }
    }

    // Connection closing: deliver what is still owed, but stop as soon as the peer is gone.
    if let Some((kind, handle)) = active_job.take()
        && let Ok(res) = handle.await
        && !emit_job_event(&mut sender, kind, generation, res).await
    {
        return;
    }
    if !pcm_buf.is_empty() {
        pending.push_back(Pending::Final(pcm_buf));
    }
    while let Some(item) = pending.pop_front() {
        let delivered = match item {
            Pending::Final(seg) => match spawn_stt(&stt, seg).await {
                Ok(res) => emit_job_event(&mut sender, JobKind::Final, generation, res).await,
                Err(_) => true,
            },
            Pending::FlushDone => send_event(&mut sender, &WsSttEvent::Flushed).await,
        };
        if !delivered {
            return;
        }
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

enum JobKind {
    Partial { generation: u64 },
    Final,
}

async fn poll_active_job(
    active: &mut Option<(JobKind, JoinHandle<crate::Result<String>>)>,
) -> Option<(JobKind, crate::Result<String>)> {
    let (_, handle) = active.as_mut()?;
    let joined = handle.await;
    let (kind, _) = active.take()?;
    match joined {
        Ok(res) => Some((kind, res)),
        Err(err) => Some((
            kind,
            Err(crate::Error::Server(format!("stt task failed: {err}"))),
        )),
    }
}

async fn emit_job_event(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    kind: JobKind,
    current_generation: u64,
    result: crate::Result<String>,
) -> bool {
    let Ok(text) = result else {
        return true;
    };
    let evt = match kind {
        JobKind::Partial { generation } if generation == current_generation => {
            WsSttEvent::Partial { text }
        }
        JobKind::Partial { .. } => return true,
        JobKind::Final => WsSttEvent::Final { text },
    };
    send_event(sender, &evt).await
}

async fn send_event(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    evt: &WsSttEvent,
) -> bool {
    let payload = serde_json::to_string(evt).unwrap_or_default();
    sender.send(Message::Text(payload.into())).await.is_ok()
}

/// Queue the remaining audio (if any) as a final, then the `flushed` acknowledgement.
fn enqueue_flush(pcm_buf: &mut Vec<f32>, pending: &mut VecDeque<Pending>) {
    if !pcm_buf.is_empty() {
        pending.push_back(Pending::Final(std::mem::take(pcm_buf)));
    }
    pending.push_back(Pending::FlushDone);
}

/// Drain complete `>= max_segment_samples` prefixes at a quiet valley without dropping audio.
fn drain_full_segments(
    pcm_buf: &mut Vec<f32>,
    sample_rate: u32,
    max_segment_samples: usize,
    pending: &mut VecDeque<Pending>,
) -> bool {
    let mut drained = false;
    while pcm_buf.len() >= max_segment_samples {
        let split_at = find_segment_split(&pcm_buf[..max_segment_samples], sample_rate)
            .clamp(1, max_segment_samples);
        let segment = pcm_buf.drain(..split_at).collect::<Vec<f32>>();
        pending.push_back(Pending::Final(segment));
        drained = true;
    }
    drained
}

fn spawn_stt(stt: &SttEngine, samples: Vec<f32>) -> JoinHandle<crate::Result<String>> {
    let engine = stt.clone();
    tokio::task::spawn_blocking(move || engine.transcribe_pcm_16k(&samples))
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

    #[test]
    fn drain_full_segments_preserves_all_samples_at_quiet_split() {
        let sr = 16_000u32;
        let max_seg = sr as usize * MAX_SEGMENT_SECS;
        let mut pcm = vec![0.4_f32; sr as usize * 45];
        // Carve a silent valley inside [18s, 20s].
        let quiet_start = sr as usize * 19;
        let quiet_end = quiet_start + sr as usize / 5;
        pcm[quiet_start..quiet_end].fill(0.0);
        let total = pcm.len();

        let mut queue = VecDeque::new();
        assert!(drain_full_segments(&mut pcm, sr, max_seg, &mut queue));
        let lens = queued_lens(&queue);
        assert_eq!(lens.len(), 2);
        let first = lens[0].expect("segment");
        assert!(first >= quiet_start && first <= quiet_end);

        let preserved: usize = lens.iter().flatten().sum::<usize>() + pcm.len();
        assert_eq!(preserved, total);
    }

    /// Sample count per queued final; `None` marks a `flushed` acknowledgement.
    fn queued_lens(queue: &VecDeque<Pending>) -> Vec<Option<usize>> {
        queue
            .iter()
            .map(|p| match p {
                Pending::Final(s) => Some(s.len()),
                Pending::FlushDone => None,
            })
            .collect()
    }

    #[test]
    fn flush_queues_remaining_audio_then_an_ack() {
        let mut pcm = vec![0.1_f32; 1_234];
        let mut queue = VecDeque::new();
        queue.push_back(Pending::Final(vec![0.0; 7])); // an earlier segment stays ahead
        enqueue_flush(&mut pcm, &mut queue);
        assert!(pcm.is_empty());
        assert_eq!(queued_lens(&queue), vec![Some(7), Some(1_234), None]);
    }

    #[test]
    fn flush_with_no_audio_still_acknowledges() {
        let mut pcm = Vec::new();
        let mut queue = VecDeque::new();
        enqueue_flush(&mut pcm, &mut queue);
        assert_eq!(queued_lens(&queue), vec![None]);
    }

    #[test]
    fn flushed_event_has_no_payload() {
        let json = serde_json::to_string(&WsSttEvent::Flushed).unwrap();
        assert_eq!(json, r#"{"event":"flushed"}"#);
    }
}
