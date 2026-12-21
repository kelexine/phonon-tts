// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-21
// Purpose: Full-duplex voice-in -> LLM -> phonon-tts voice-out interactive loop (`voice-chat`).

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Args;
use futures_util::StreamExt;
use phonon_tts::capture::{MicCapture, UtteranceSegmenter};
use phonon_tts::config::EngineConfig;
use phonon_tts::engine::{SynthesisRequest, TextChunker, TtsEngine, has_speakable_content};
use phonon_tts::llm::{STYLE_RESET, SseEvent, SseLineBuffer, ThinkStyler, parse_chat_line};
use phonon_tts::playback::AudioPlayer;
use phonon_tts::stt::{DEFAULT_STT_WEIGHTS_DIR, SttConfig, SttEngine, SttQuantMode};
use serde::Serialize;

/// Time allowed to establish the TCP/TLS connection to the LLM endpoint.
const LLM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Longest silence tolerated on an open LLM stream before the turn is abandoned.
const LLM_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Room-reverb allowance after playback ends, before the microphone queue is discarded.
const ECHO_TAIL_GUARD: Duration = Duration::from_millis(250);

/// Arguments for `phonon-tts voice-chat`.
#[derive(Debug, Args)]
pub struct VoiceChatArgs {
    /// OpenAI-compatible `/v1/chat/completions` URL (e.g. `llama-server` or Ollama).
    #[arg(long, default_value = "http://127.0.0.1:8081/v1/chat/completions")]
    pub llm_url: String,

    /// Model name passed to the LLM endpoint.
    #[arg(long, default_value = "local-model")]
    pub model: String,

    /// Optional bearer API key for the LLM endpoint (falls back to `OPENAI_API_KEY` env var).
    #[arg(long)]
    pub api_key: Option<String>,

    /// System prompt for the assistant.
    #[arg(
        long,
        default_value = "You are a concise, helpful voice assistant. Reply in short spoken sentences without markdown."
    )]
    pub system: String,

    /// Maximum chat messages kept in context (the system prompt is always kept; 0 = unlimited).
    #[arg(long, default_value_t = 24)]
    pub max_history: usize,

    /// Path to Moonshine Streaming weights directory.
    #[arg(long, default_value = DEFAULT_STT_WEIGHTS_DIR)]
    pub stt_weights: PathBuf,

    /// Quantization precision for Moonshine linear weights.
    #[arg(long, value_enum, default_value_t = SttQuantMode::Q8)]
    pub stt_quant: SttQuantMode,

    /// Minimum RMS level treated as speech. The threshold also adapts upward to ambient noise on
    /// its own; raise this for a microphone with constant hiss (`RUST_LOG=debug` shows levels).
    #[arg(long, default_value_t = 0.004)]
    pub vad_threshold: f32,
}

#[derive(Clone, Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

impl ChatMessage {
    fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            content: content.into(),
        }
    }
}

/// Run the full-duplex `voice-chat` loop.
pub fn run(engine_cfg: &EngineConfig, args: &VoiceChatArgs) -> Result<()> {
    let tts = TtsEngine::load(engine_cfg).context("failed to load Phonon TTS weights")?;
    let stt = SttEngine::load(&SttConfig {
        model_dir: args.stt_weights.clone(),
        quant: args.stt_quant,
    })
    .context("failed to load Moonshine STT weights")?;

    let player = AudioPlayer::open(tts.sample_rate())?;
    let mic = MicCapture::open(stt.sample_rate())?;
    let mut segmenter =
        UtteranceSegmenter::new(stt.sample_rate()).with_min_threshold(args.vad_threshold);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize tokio runtime")?;
    let client = reqwest::Client::builder()
        .connect_timeout(LLM_CONNECT_TIMEOUT)
        .build()
        .context("failed to build HTTP client")?;

    let mut history = vec![ChatMessage::new("system", args.system.clone())];
    let color = stdout_supports_color();

    eprintln!("Voice chat ready. Speak into your mic (Ctrl+C to exit)...");

    loop {
        let chunk = mic.recv()?;
        let Some(utterance) = segmenter.push(&chunk) else {
            continue;
        };

        let user_text = match stt.transcribe_pcm_16k(&utterance) {
            Ok(text) => text,
            Err(err) => {
                tracing::warn!(error = %err, "transcription failed; waiting for the next utterance");
                continue;
            }
        };
        if user_text.is_empty() {
            continue;
        }
        println!("\n[You]: {user_text}");
        history.push(ChatMessage::new("user", user_text));
        trim_history(&mut history, args.max_history);

        let reply = rt.block_on(stream_llm_and_speak(
            &client,
            args,
            &history,
            &tts,
            &player,
            engine_cfg.default_voice.as_deref(),
            color,
        ));
        if color {
            // Covers early exits (errors) that left a reasoning span open.
            print!("{STYLE_RESET}");
        }
        record_turn(&mut history, reply);

        // The microphone kept listening while the assistant spoke, so its queue now holds the
        // assistant's own voice. Let the room tail off, then discard it before listening again.
        std::thread::sleep(ECHO_TAIL_GUARD);
        let dropped = mic.drain_pending();
        segmenter.reset();
        tracing::debug!(
            dropped_chunks = dropped,
            "discarded microphone audio captured during playback"
        );
    }
}

/// Keep the system prompt plus the newest `max_messages` messages (0 = unlimited).
///
/// The retained conversation never starts with an assistant message, which strict chat templates
/// reject.
fn trim_history(history: &mut Vec<ChatMessage>, max_messages: usize) {
    if max_messages == 0 {
        return;
    }
    let first_kept_slot = usize::from(history.first().is_some_and(|m| m.role == "system"));
    let keep_from = history
        .len()
        .saturating_sub(max_messages)
        .max(first_kept_slot);
    history.drain(first_kept_slot..keep_from);
    while history
        .get(first_kept_slot)
        .is_some_and(|m| m.role == "assistant")
    {
        history.remove(first_kept_slot);
    }
}

/// Fold the outcome of one LLM/TTS turn into the conversation history.
///
/// A failed or empty turn removes its dangling user message, so the history never holds two
/// consecutive user messages (which strict chat templates reject).
fn record_turn(history: &mut Vec<ChatMessage>, outcome: Result<String>) {
    match outcome {
        Ok(text) if !text.trim().is_empty() => history.push(ChatMessage::new("assistant", text)),
        Ok(_) => drop_dangling_user(history),
        Err(err) => {
            tracing::error!(error = %err, "LLM/TTS turn failed");
            drop_dangling_user(history);
        }
    }
}

fn drop_dangling_user(history: &mut Vec<ChatMessage>) {
    if history.last().is_some_and(|m| m.role == "user") {
        history.pop();
    }
}

async fn stream_llm_and_speak(
    client: &reqwest::Client,
    args: &VoiceChatArgs,
    history: &[ChatMessage],
    tts: &TtsEngine,
    player: &AudioPlayer,
    voice: Option<&str>,
    color: bool,
) -> Result<String> {
    let body = serde_json::json!({
        "model": args.model,
        "messages": history,
        "stream": true
    });

    let mut req = client.post(&args.llm_url).json(&body);
    let env_key = std::env::var("OPENAI_API_KEY").ok();
    if let Some(key) = args.api_key.as_deref().or(env_key.as_deref()) {
        req = req.bearer_auth(key);
    }

    let resp = req.send().await.context("failed to reach LLM endpoint")?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        anyhow::bail!("LLM endpoint returned {status}: {text}");
    }

    let mut stream = resp.bytes_stream();
    let mut lines = SseLineBuffer::default();
    let mut full_reply = String::new();
    let mut chunker = TextChunker::default();
    let mut styler = ThinkStyler::new(color);
    let mut finished = false;

    print!("[Assistant]: ");
    while !finished {
        let batch = match tokio::time::timeout(LLM_STREAM_IDLE_TIMEOUT, stream.next()).await {
            Err(_) => anyhow::bail!(
                "LLM stream stalled: no data for {}s",
                LLM_STREAM_IDLE_TIMEOUT.as_secs()
            ),
            Ok(Some(item)) => lines.push(&item.context("LLM stream error")?),
            Ok(None) => {
                finished = true;
                lines.finish().into_iter().collect()
            }
        };

        for line in batch {
            match parse_chat_line(&line) {
                SseEvent::Delta(delta) => {
                    print!("{}", styler.push(&delta));
                    let _ = std::io::stdout().flush();
                    full_reply.push_str(&delta);
                    for phrase in chunker.push(&delta) {
                        speak_phrase(tts, player, &phrase, voice)?;
                    }
                }
                SseEvent::Done => {
                    finished = true;
                    break;
                }
                SseEvent::Ignore => {}
            }
        }
    }
    println!("{}", styler.finish());

    for phrase in chunker.finish() {
        speak_phrase(tts, player, &phrase, voice)?;
    }
    player.drain();
    Ok(full_reply)
}

/// ANSI styling only on an interactive terminal, and never when `NO_COLOR` is set.
fn stdout_supports_color() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn speak_phrase(
    tts: &TtsEngine,
    player: &AudioPlayer,
    phrase: &str,
    voice: Option<&str>,
) -> Result<()> {
    // The engine rejects text without a letter or digit; one stray "…" must not kill the turn.
    if !has_speakable_content(phrase) {
        return Ok(());
    }
    let mut req = SynthesisRequest::new(phrase);
    if let Some(v) = voice {
        req = req.with_voice(v);
    }
    for chunk in tts.stream(&req)? {
        player.push_samples(&chunk?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::new(role, content)
    }

    fn roles(history: &[ChatMessage]) -> Vec<&str> {
        history.iter().map(|m| m.role.as_str()).collect()
    }

    #[test]
    fn trim_history_keeps_system_and_newest_messages() {
        let mut h = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
            msg("assistant", "a2"),
            msg("user", "u3"),
        ];
        trim_history(&mut h, 3);
        assert_eq!(roles(&h), vec!["system", "user", "assistant", "user"]);
        assert_eq!(h[1].content, "u2");
    }

    #[test]
    fn trim_history_never_starts_the_conversation_with_an_assistant_reply() {
        let mut h = vec![
            msg("system", "s"),
            msg("user", "u1"),
            msg("assistant", "a1"),
            msg("user", "u2"),
        ];
        trim_history(&mut h, 2); // would keep [a1, u2]
        assert_eq!(roles(&h), vec!["system", "user"]);
        assert_eq!(h[1].content, "u2");
    }

    #[test]
    fn trim_history_zero_means_unlimited_and_short_histories_are_untouched() {
        let mut h = vec![msg("system", "s"), msg("user", "u1")];
        trim_history(&mut h, 0);
        assert_eq!(h.len(), 2);
        trim_history(&mut h, 10);
        assert_eq!(h.len(), 2);
    }

    #[test]
    fn trim_history_works_without_a_system_message() {
        let mut h = vec![msg("user", "u1"), msg("assistant", "a1"), msg("user", "u2")];
        trim_history(&mut h, 2);
        assert_eq!(roles(&h), vec!["user"]);
        assert_eq!(h[0].content, "u2");
    }

    #[test]
    fn record_turn_appends_the_assistant_reply() {
        let mut h = vec![msg("system", "s"), msg("user", "hi")];
        record_turn(&mut h, Ok("hello".into()));
        assert_eq!(roles(&h), vec!["system", "user", "assistant"]);
    }

    #[test]
    fn record_turn_drops_the_dangling_user_message_on_failure_or_empty_reply() {
        let mut failed = vec![msg("system", "s"), msg("user", "hi")];
        record_turn(&mut failed, Err(anyhow::anyhow!("connection refused")));
        assert_eq!(roles(&failed), vec!["system"]);

        let mut empty = vec![msg("system", "s"), msg("user", "hi")];
        record_turn(&mut empty, Ok("   ".into()));
        assert_eq!(roles(&empty), vec!["system"]);
    }
}
