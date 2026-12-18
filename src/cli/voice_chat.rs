// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Full-duplex voice-in -> LLM -> phonon-tts voice-out interactive loop (`voice-chat`).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use clap::Args;
use futures_util::StreamExt;
use phonon_tts::capture::{MicCapture, UtteranceSegmenter};
use phonon_tts::config::EngineConfig;
use phonon_tts::engine::{SynthesisRequest, TextChunker, TtsEngine};
use phonon_tts::playback::AudioPlayer;
use phonon_tts::stt::{DEFAULT_STT_WEIGHTS_DIR, SttConfig, SttEngine, SttQuantMode};
use serde::{Deserialize, Serialize};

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

    /// Path to Moonshine Streaming weights directory.
    #[arg(long, default_value = DEFAULT_STT_WEIGHTS_DIR)]
    pub stt_weights: PathBuf,

    /// Quantization precision for Moonshine linear weights.
    #[arg(long, value_enum, default_value_t = SttQuantMode::Q8)]
    pub stt_quant: SttQuantMode,
}

#[derive(Clone, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct SseChunk {
    choices: Vec<SseChoice>,
}

#[derive(Deserialize)]
struct SseChoice {
    delta: SseDelta,
}

#[derive(Deserialize)]
struct SseDelta {
    #[serde(default)]
    content: Option<String>,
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
    let mut segmenter = UtteranceSegmenter::new(stt.sample_rate());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize tokio runtime")?;
    let client = reqwest::Client::new();

    let speaking = Arc::new(AtomicBool::new(false));
    let mut history = vec![ChatMessage {
        role: "system".to_string(),
        content: args.system.clone(),
    }];

    eprintln!("Voice chat ready. Speak into your mic (Ctrl+C to exit)...");

    loop {
        let chunk = mic.recv()?;
        if speaking.load(Ordering::Relaxed) {
            continue;
        }
        let Some(utterance) = segmenter.push(&chunk) else {
            continue;
        };

        let user_text = stt.transcribe_pcm_16k(&utterance)?;
        if user_text.is_empty() {
            continue;
        }
        println!("\n[You]: {user_text}");
        history.push(ChatMessage {
            role: "user".to_string(),
            content: user_text,
        });

        speaking.store(true, Ordering::Relaxed);
        let reply = rt.block_on(stream_llm_and_speak(
            &client,
            args,
            &history,
            &tts,
            &player,
            engine_cfg.default_voice.as_deref(),
        ));
        speaking.store(false, Ordering::Relaxed);

        match reply {
            Ok(assistant_text) if !assistant_text.is_empty() => {
                history.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: assistant_text,
                });
            }
            Ok(_) => {}
            Err(err) => tracing::error!(error = %err, "LLM/TTS turn failed"),
        }
    }
}

async fn stream_llm_and_speak(
    client: &reqwest::Client,
    args: &VoiceChatArgs,
    history: &[ChatMessage],
    tts: &TtsEngine,
    player: &AudioPlayer,
    voice: Option<&str>,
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
    let mut sse_buf = String::new();
    let mut full_reply = String::new();
    let mut chunker = TextChunker::default();

    print!("[Assistant]: ");
    while let Some(item) = stream.next().await {
        let bytes = item?;
        sse_buf.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(pos) = sse_buf.find('\n') {
            let line = sse_buf[..pos].trim().to_string();
            sse_buf.drain(..pos + 1);
            if let Some(delta) = parse_sse_delta(&line) {
                print!("{delta}");
                full_reply.push_str(&delta);
                for phrase in chunker.push(&delta) {
                    speak_phrase(tts, player, &phrase, voice)?;
                }
            }
        }
    }
    println!();

    if let Some(tail) = chunker.flush() {
        speak_phrase(tts, player, &tail, voice)?;
    }
    player.drain();
    Ok(full_reply)
}

fn parse_sse_delta(line: &str) -> Option<String> {
    let data = line.strip_prefix("data: ")?.trim();
    if data == "[DONE]" {
        return None;
    }
    let parsed: SseChunk = serde_json::from_str(data).ok()?;
    parsed.choices.into_iter().next()?.delta.content
}

fn speak_phrase(
    tts: &TtsEngine,
    player: &AudioPlayer,
    phrase: &str,
    voice: Option<&str>,
) -> Result<()> {
    let mut req = SynthesisRequest::new(phrase);
    if let Some(v) = voice {
        req = req.with_voice(v);
    }
    for chunk in tts.stream(&req)? {
        player.push_samples(&chunk?);
    }
    Ok(())
}
