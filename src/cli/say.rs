// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: One-shot speech synthesis subcommand (`say`).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use phonon_tts::config::{EngineConfig, builtin_voice_names, is_builtin_voice};
use phonon_tts::engine::{SynthesisRequest, TtsEngine, has_speakable_content};

/// Arguments for `phonon-tts say`.
#[derive(Debug, Args)]
pub struct SayArgs {
    /// Text to synthesize.
    pub text: Vec<String>,

    /// Optional output WAV file path. Plays live audio when omitted.
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// Run the `say` subcommand.
pub fn run(engine_cfg: &EngineConfig, args: &SayArgs) -> Result<()> {
    let text = args.text.join(" ");
    if !has_speakable_content(&text) {
        anyhow::bail!(
            "provide speakable text (letters or digits), e.g. `phonon-tts say \"Hello world\"`"
        );
    }
    if let Some(voice) = &engine_cfg.default_voice
        && !is_builtin_voice(voice)
    {
        anyhow::bail!(
            "unknown voice '{voice}'; available voices: {}",
            builtin_voice_names()
        );
    }

    let engine = TtsEngine::load(engine_cfg).context("failed to load Phonon TTS weights")?;
    let mut req = SynthesisRequest::new(text);
    if let Some(voice) = &engine_cfg.default_voice {
        req = req.with_voice(voice);
    }

    if let Some(out_path) = &args.output {
        let pcm = engine.synthesize(&req)?;
        ptts::wav::write_wav_file(out_path, &pcm, engine.sample_rate())?;
        let secs = pcm.len() as f32 / engine.sample_rate() as f32;
        println!("wrote {} ({secs:.2}s)", out_path.display());
        return Ok(());
    }

    play_live(&engine, &req)
}

#[cfg(feature = "playback")]
fn play_live(engine: &TtsEngine, req: &SynthesisRequest) -> Result<()> {
    let player = phonon_tts::playback::AudioPlayer::open(engine.sample_rate())?;
    let stream = engine.stream(req)?;
    for chunk in stream {
        let samples = chunk?;
        player.push_samples(&samples);
    }
    player.drain();
    Ok(())
}

#[cfg(not(feature = "playback"))]
fn play_live(_engine: &TtsEngine, _req: &SynthesisRequest) -> Result<()> {
    anyhow::bail!(
        "live playback is disabled; rebuild with `--features playback` or pass `-o out.wav`"
    )
}
