// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-20
// Purpose: File and live microphone transcription subcommand (`transcribe`).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use phonon_tts::stt::{DEFAULT_STT_WEIGHTS_DIR, SttConfig, SttEngine, SttQuantMode};

/// Arguments for `phonon-tts transcribe`.
#[derive(Debug, Args)]
pub struct TranscribeArgs {
    /// Input audio file to transcribe (WAV, MP3, FLAC, OGG, M4A; omit with `--mic`).
    pub file: Option<PathBuf>,

    /// Stream live audio from the default microphone.
    #[arg(long)]
    pub mic: bool,

    /// Path to Moonshine Streaming weights directory.
    #[arg(long, default_value = DEFAULT_STT_WEIGHTS_DIR)]
    pub stt_weights: PathBuf,

    /// Quantization precision for Moonshine linear weights.
    #[arg(long, value_enum, default_value_t = SttQuantMode::Q8)]
    pub stt_quant: SttQuantMode,

    /// Minimum RMS level treated as speech with `--mic`. The threshold also adapts upward to
    /// ambient noise on its own; raise this for a microphone with constant hiss.
    /// Run with `RUST_LOG=debug` to watch the live level and noise floor.
    #[arg(long, default_value_t = 0.004)]
    pub vad_threshold: f32,
}

/// Run the `transcribe` subcommand.
pub fn run(args: &TranscribeArgs) -> Result<()> {
    let stt = SttEngine::load(&SttConfig {
        model_dir: args.stt_weights.clone(),
        quant: args.stt_quant,
    })
    .context("failed to load Moonshine STT weights")?;

    if args.mic {
        return run_mic(&stt, args.vad_threshold);
    }

    let path = args
        .file
        .as_ref()
        .context("provide an audio file path or pass `--mic`")?;
    let samples = phonon_tts::capture::load_audio_file(path, stt.sample_rate())
        .with_context(|| format!("failed to decode audio {}", path.display()))?;
    let text = stt.transcribe_pcm_16k(&samples)?;
    println!("{text}");
    Ok(())
}

#[cfg(feature = "playback")]
fn run_mic(stt: &SttEngine, vad_threshold: f32) -> Result<()> {
    let mic = phonon_tts::capture::MicCapture::open(stt.sample_rate())?;
    let mut segmenter = phonon_tts::capture::UtteranceSegmenter::new(stt.sample_rate())
        .with_min_threshold(vad_threshold);
    eprintln!("Listening on microphone (Ctrl+C to stop)...");

    loop {
        let chunk = mic.recv()?;
        if let Some(utterance) = segmenter.push(&chunk) {
            match stt.transcribe_pcm_16k(&utterance) {
                Ok(text) if !text.is_empty() => println!("{text}"),
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "transcription failed; still listening");
                }
            }
        }
    }
}

#[cfg(not(feature = "playback"))]
fn run_mic(_stt: &SttEngine, _vad_threshold: f32) -> Result<()> {
    anyhow::bail!("microphone capture requires the `playback` feature")
}
