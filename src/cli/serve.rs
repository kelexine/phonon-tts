// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: HTTP (OpenAI-compatible TTS + STT) + WebSocket server subcommand (`serve`).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use phonon_tts::config::EngineConfig;
use phonon_tts::engine::TtsEngine;
#[cfg(feature = "stt")]
use phonon_tts::stt::{DEFAULT_STT_WEIGHTS_DIR, SttConfig, SttEngine, SttQuantMode};

/// Arguments for `phonon-tts serve`.
#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Host address to bind.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// TCP port to listen on.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Optional Moonshine STT weights directory (auto-loaded when present).
    #[arg(long, default_value = DEFAULT_STT_WEIGHTS_DIR)]
    pub stt_weights: PathBuf,

    /// Quantization precision for Moonshine STT linear weights.
    #[arg(long, value_enum, default_value_t = SttQuantMode::Q8)]
    pub stt_quant: SttQuantMode,

    /// Disable loading the STT engine even if weights exist.
    #[arg(long)]
    pub no_stt: bool,
}

/// Run the `serve` subcommand.
pub fn run(engine_cfg: &EngineConfig, args: &ServeArgs) -> Result<()> {
    #[cfg(not(feature = "server"))]
    {
        let _ = (engine_cfg, args);
        anyhow::bail!("`serve` requires the `server` feature");
    }

    #[cfg(feature = "server")]
    {
        let engine = TtsEngine::load(engine_cfg).context("failed to load Phonon TTS weights")?;

        #[cfg(feature = "stt")]
        let stt = if !args.no_stt && args.stt_weights.join("model.safetensors").exists() {
            Some(
                SttEngine::load(&SttConfig {
                    model_dir: args.stt_weights.clone(),
                    quant: args.stt_quant,
                })
                .context("failed to load Moonshine STT weights")?,
            )
        } else {
            None
        };

        let server_cfg = phonon_tts::server::ServerConfig {
            host: args.host.clone(),
            port: args.port,
        };
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .context("failed to initialize tokio runtime")?;
        #[cfg(feature = "stt")]
        rt.block_on(phonon_tts::server::serve(engine, stt, server_cfg))?;
        #[cfg(not(feature = "stt"))]
        rt.block_on(phonon_tts::server::serve(engine, server_cfg))?;
        Ok(())
    }
}
