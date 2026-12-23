// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: CLI argument definitions and subcommand dispatch.

#[cfg(feature = "download")]
pub mod download;
pub mod pipe;
#[cfg(feature = "stt")]
pub mod quantize;
pub mod say;
pub mod serve;
#[cfg(feature = "stt")]
pub mod transcribe;
#[cfg(feature = "voice-chat")]
pub mod voice_chat;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use phonon_tts::config::{BUILTIN_VOICES, DEFAULT_WEIGHTS_DIR, EngineConfig, QuantMode};

/// Local streaming Phonon TTS + Moonshine STT CLI and OpenAI/WebSocket server.
#[derive(Debug, Parser)]
#[command(name = "phonon-tts", version, about)]
pub struct Cli {
    #[command(flatten)]
    pub global: GlobalArgs,

    #[command(subcommand)]
    pub command: Command,
}

/// Shared model loading options across subcommands.
#[derive(Debug, Args)]
pub struct GlobalArgs {
    /// Path to local TTS model directory (or hf:// repo with --features hub).
    #[arg(long, global = true, default_value = DEFAULT_WEIGHTS_DIR)]
    pub weights: PathBuf,

    /// TTS weight quantization format.
    #[arg(long, global = true, value_enum, default_value_t = QuantMode::Q8)]
    pub quant: QuantMode,

    /// Default TTS voice name or checkpoint ID (defaults to Tilly on 4.5m, or `default` on 13.3m/31m).
    #[arg(long, global = true)]
    pub voice: Option<String>,
}

impl GlobalArgs {
    /// Convert CLI flags into an [`EngineConfig`].
    #[must_use]
    pub fn to_engine_config(&self) -> EngineConfig {
        EngineConfig {
            model_source: self.weights.clone(),
            quant: self.quant,
            default_voice: self.voice.clone(),
            ..EngineConfig::default()
        }
    }
}

/// Available CLI subcommands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Synthesize text and play it live or write to a WAV file.
    Say(say::SayArgs),
    /// Read streaming text from stdin (e.g. an LLM pipe) and speak on the fly.
    Pipe(pipe::PipeArgs),
    /// Transcribe a WAV file or live microphone stream using Moonshine Streaming Tiny.
    #[cfg(feature = "stt")]
    Transcribe(transcribe::TranscribeArgs),
    /// Full-duplex voice-in (Moonshine) -> LLM -> voice-out (Phonon) chat loop.
    #[cfg(feature = "voice-chat")]
    VoiceChat(voice_chat::VoiceChatArgs),
    /// Run the OpenAI-compatible HTTP (TTS + STT) and WebSocket streaming server.
    Serve(serve::ServeArgs),
    /// Download TTS and/or STT models from Hugging Face (checks gated access).
    #[cfg(feature = "download")]
    Download(download::DownloadArgs),
    /// Quantize Moonshine Streaming `model.safetensors` into a compact `Q8_0` GGUF file.
    #[cfg(feature = "stt")]
    QuantizeStt(quantize::QuantizeSttArgs),
    /// List all built-in voices.
    Voices,
}

/// Execute the parsed CLI command.
pub fn run(cli: Cli) -> Result<()> {
    let engine_cfg = cli.global.to_engine_config();
    match cli.command {
        Command::Say(args) => say::run(&engine_cfg, &args),
        Command::Pipe(args) => pipe::run(&engine_cfg, &args),
        #[cfg(feature = "stt")]
        Command::Transcribe(args) => transcribe::run(&args),
        #[cfg(feature = "voice-chat")]
        Command::VoiceChat(args) => voice_chat::run(&engine_cfg, &args),
        Command::Serve(args) => serve::run(&engine_cfg, &args),
        #[cfg(feature = "download")]
        Command::Download(args) => download::run(&args),
        #[cfg(feature = "stt")]
        Command::QuantizeStt(args) => quantize::run(&args),
        Command::Voices => {
            print_voices();
            Ok(())
        }
    }
}

fn print_voices() {
    println!("{:<12} {:<8} CHECKPOINT_ID", "NAME", "GENDER");
    for &(name, id, gender) in BUILTIN_VOICES {
        println!("{name:<12} {gender:<8} {id}");
    }
}
