// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Streaming stdin/LLM pipe subcommand (`pipe`) for speaking text on the fly.

#[cfg(feature = "playback")]
use std::io::{self, BufRead};

#[cfg(feature = "playback")]
use anyhow::Context;
use anyhow::Result;
use clap::Args;
use phonon_tts::config::EngineConfig;
#[cfg(feature = "playback")]
use phonon_tts::engine::{SynthesisRequest, TextChunker, TtsEngine, has_speakable_content};

/// Arguments for `phonon-tts pipe`.
#[derive(Debug, Args)]
pub struct PipeArgs {
    /// Minimum characters before soft punctuation (`,` `;` `:`) triggers speech.
    #[arg(long, default_value_t = 48)]
    pub soft_min_chars: usize,

    /// Echo incoming stdin lines back to stdout (useful when chaining in a pipeline).
    #[arg(long)]
    pub tee: bool,
}

/// Run the `pipe` subcommand.
pub fn run(engine_cfg: &EngineConfig, args: &PipeArgs) -> Result<()> {
    #[cfg(not(feature = "playback"))]
    {
        let _ = (engine_cfg, args);
        anyhow::bail!("`pipe` requires the `playback` feature");
    }

    #[cfg(feature = "playback")]
    run_playback_pipe(engine_cfg, args)
}

#[cfg(feature = "playback")]
fn run_playback_pipe(engine_cfg: &EngineConfig, args: &PipeArgs) -> Result<()> {
    let engine = TtsEngine::load(engine_cfg).context("failed to load Phonon TTS weights")?;
    let player = phonon_tts::playback::AudioPlayer::open(engine.sample_rate())?;

    let mut active_voice = engine_cfg.default_voice.clone();
    let mut chunker = TextChunker::new(args.soft_min_chars);
    let stdin = io::stdin();

    for line_res in stdin.lock().lines() {
        let line = line_res.context("failed reading stdin")?;
        if args.tee {
            println!("{line}");
        }

        if let Some(new_voice) = parse_voice_command(&line) {
            active_voice = Some(new_voice);
            continue;
        }
        if line.trim() == "/quit" {
            break;
        }

        let mut phrases = chunker.push(&line);
        // A lone newline is a soft wrap; a paragraph break makes each input line its own unit.
        phrases.extend(chunker.push("\n\n"));
        for phrase in phrases {
            speak_phrase(&engine, &player, &phrase, active_voice.as_deref())?;
        }
    }

    if let Some(tail) = chunker.flush() {
        speak_phrase(&engine, &player, &tail, active_voice.as_deref())?;
    }
    player.drain();
    Ok(())
}

#[cfg(feature = "playback")]
fn speak_phrase(
    engine: &TtsEngine,
    player: &phonon_tts::playback::AudioPlayer,
    phrase: &str,
    voice: Option<&str>,
) -> Result<()> {
    if !has_speakable_content(phrase) {
        return Ok(());
    }
    let mut req = SynthesisRequest::new(phrase);
    if let Some(v) = voice {
        req = req.with_voice(v);
    }
    let stream = engine.stream(&req)?;
    for chunk in stream {
        player.push_samples(&chunk?);
    }
    Ok(())
}

#[cfg(any(feature = "playback", test))]
fn parse_voice_command(line: &str) -> Option<String> {
    let trimmed = line.trim();
    trimmed
        .strip_prefix("/voice ")
        .map(phonon_tts::config::resolve_voice_name)
        .filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_voice_switch() {
        assert_eq!(
            parse_voice_command("/voice harper"),
            Some("4SZHfMpw-p46Ywgs.ba7a5a45@300".into())
        );
        assert_eq!(parse_voice_command("hello world"), None);
    }
}
