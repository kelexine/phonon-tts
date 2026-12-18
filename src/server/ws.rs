// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: WebSocket /ws/tts handler for bidirectional streaming text-to-speech.

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};

use crate::engine::{SynthesisRequest, TextChunker, TtsEngine, pcm_f32_to_i16_le};
use crate::server::AppState;

/// Incoming JSON message on `/ws/tts`.
#[derive(Debug, Deserialize)]
struct WsInput {
    #[serde(default)]
    text: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    flush: bool,
}

/// Outgoing JSON status event on `/ws/tts`.
#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum WsEvent {
    Ready { sample_rate: u32 },
    PhraseDone { text: String },
    Flushed,
    Error { message: String },
}

/// `GET /ws/tts`
pub async fn ws_tts(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, state.engine))
}

async fn handle_socket(socket: WebSocket, engine: TtsEngine) {
    let (mut sender, mut receiver) = socket.split();
    let ready = serde_json::to_string(&WsEvent::Ready {
        sample_rate: engine.sample_rate(),
    })
    .unwrap_or_default();
    if sender.send(Message::Text(ready.into())).await.is_err() {
        return;
    }

    let mut chunker = TextChunker::default();
    let mut active_voice: Option<String> = None;

    while let Some(Ok(msg)) = receiver.next().await {
        match msg {
            Message::Text(raw) => {
                let (text, flush) = parse_ws_message(&raw, &mut active_voice);
                let mut phrases = chunker.push(&text);
                if flush && let Some(tail) = chunker.flush() {
                    phrases.push(tail);
                }

                for phrase in phrases {
                    if !stream_phrase(&mut sender, &engine, &phrase, active_voice.as_deref()).await
                    {
                        return;
                    }
                }

                if flush {
                    let evt = serde_json::to_string(&WsEvent::Flushed).unwrap_or_default();
                    if sender.send(Message::Text(evt.into())).await.is_err() {
                        return;
                    }
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
}

fn parse_ws_message(raw: &str, active_voice: &mut Option<String>) -> (String, bool) {
    if let Ok(parsed) = serde_json::from_str::<WsInput>(raw) {
        if let Some(voice) = parsed.voice {
            *active_voice = Some(voice);
        }
        (parsed.text, parsed.flush)
    } else {
        (raw.to_string(), false)
    }
}

async fn stream_phrase(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    engine: &TtsEngine,
    phrase: &str,
    voice: Option<&str>,
) -> bool {
    let mut req = SynthesisRequest::new(phrase);
    if let Some(v) = voice {
        req = req.with_voice(v);
    }

    let engine_cloned = engine.clone();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<crate::Result<Vec<f32>>>(16);

    tokio::task::spawn_blocking(move || match engine_cloned.stream(&req) {
        Ok(stream) => {
            for chunk in stream {
                if tx.blocking_send(chunk.map_err(Into::into)).is_err() {
                    break;
                }
            }
        }
        Err(err) => {
            let _ = tx.blocking_send(Err(err));
        }
    });

    while let Some(item) = rx.recv().await {
        match item {
            Ok(samples) => {
                let bytes = pcm_f32_to_i16_le(&samples);
                if sender.send(Message::Binary(bytes.into())).await.is_err() {
                    return false;
                }
            }
            Err(err) => {
                let evt = serde_json::to_string(&WsEvent::Error {
                    message: err.to_string(),
                })
                .unwrap_or_default();
                let _ = sender.send(Message::Text(evt.into())).await;
                return true;
            }
        }
    }

    let done = serde_json::to_string(&WsEvent::PhraseDone {
        text: phrase.to_string(),
    })
    .unwrap_or_default();
    sender.send(Message::Text(done.into())).await.is_ok()
}
