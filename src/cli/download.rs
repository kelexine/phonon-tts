// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: CLI subcommand to download TTS and STT models from Hugging Face with access checks.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, ValueEnum};
use phonon_tts::config::DEFAULT_WEIGHTS_DIR;
use phonon_tts::download::{
    DEFAULT_STT_REPO, DEFAULT_TTS_REPO, UPSTREAM_STT_REPO, download_stt, download_tts,
    resolve_tts_download_dir,
};
use phonon_tts::stt::DEFAULT_STT_WEIGHTS_DIR;

/// Which model(s) to download.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum DownloadTarget {
    #[default]
    All,
    Tts,
    Stt,
}

/// Arguments for `phonon-tts download`.
#[derive(Debug, Args)]
pub struct DownloadArgs {
    /// Target model set to fetch.
    #[arg(value_enum, default_value_t = DownloadTarget::All)]
    pub target: DownloadTarget,

    /// Hugging Face repo ID for the Phonon TTS model.
    #[arg(long, default_value = DEFAULT_TTS_REPO)]
    pub tts_repo: String,

    /// Destination directory for TTS weights.
    #[arg(long, default_value = DEFAULT_WEIGHTS_DIR)]
    pub tts_dir: PathBuf,

    /// Hugging Face repo ID for the Moonshine STT model.
    #[arg(long)]
    pub stt_repo: Option<String>,

    /// Destination directory for STT weights.
    #[arg(long, default_value = DEFAULT_STT_WEIGHTS_DIR)]
    pub stt_dir: PathBuf,

    /// Download upstream F32 `model.safetensors` instead of pre-quantized `moonshine-streaming-tiny-Q8_0.gguf`.
    #[arg(long)]
    pub stt_upstream: bool,

    /// Re-download files even if they already exist locally.
    #[arg(long)]
    pub force: bool,
}

/// Execute `phonon-tts download`.
pub fn run(args: &DownloadArgs) -> Result<()> {
    if matches!(args.target, DownloadTarget::All | DownloadTarget::Tts) {
        let dest_dir = resolve_tts_download_dir(&args.tts_dir, &args.tts_repo);
        println!(
            "Downloading TTS model {} -> {}",
            args.tts_repo,
            dest_dir.display()
        );
        let files = download_tts(&args.tts_repo, &dest_dir, args.force)?;
        println!("TTS ready ({} file(s) downloaded).", files.len());
    }

    if matches!(args.target, DownloadTarget::All | DownloadTarget::Stt) {
        let repo = args.stt_repo.as_deref().unwrap_or(if args.stt_upstream {
            UPSTREAM_STT_REPO
        } else {
            DEFAULT_STT_REPO
        });
        println!("Downloading STT model {repo} -> {}", args.stt_dir.display());
        let files = download_stt(repo, &args.stt_dir, args.stt_upstream, args.force)?;
        println!("STT ready ({} file(s) downloaded).", files.len());
    }

    Ok(())
}
