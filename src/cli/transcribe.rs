// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-20
// Purpose: File and live microphone transcription subcommand (`transcribe`).

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::mpsc;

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

    /// Show live interim transcripts on stderr while speaking with `--mic`.
    #[arg(long)]
    pub partials: bool,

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
        return run_mic(&stt, args.vad_threshold, args.partials);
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
const DEFAULT_PARTIAL_COLS: usize = 76;

/// Return a single-line word-aligned tail of `text` fitting within `max_chars` Unicode scalar values.
#[cfg(feature = "playback")]
fn truncate_tail_words(text: &str, max_chars: usize) -> &str {
    let total = text.chars().count();
    if total <= max_chars {
        return text;
    }
    let skip = total - max_chars;
    let start = text
        .char_indices()
        .nth(skip)
        .map_or(text.len(), |(idx, _)| idx);
    let tail = &text[start..];
    if let Some(ws) = tail.find(char::is_whitespace) {
        let after = tail[ws..].trim_start();
        if !after.is_empty() {
            return after;
        }
    }
    tail
}

#[cfg(feature = "playback")]
struct PartialWorker {
    tx: mpsc::Sender<(u64, Vec<f32>)>,
    rx: mpsc::Receiver<(u64, String)>,
    in_flight: bool,
    generation: u64,
    last_len: usize,
    step_samples: usize,
    ansi: bool,
}

#[cfg(feature = "playback")]
impl PartialWorker {
    fn spawn(stt: &SttEngine) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<(u64, Vec<f32>)>();
        let (res_tx, res_rx) = mpsc::channel::<(u64, String)>();
        let engine = stt.clone();
        std::thread::spawn(move || {
            while let Ok((req_gen, samples)) = req_rx.recv() {
                let text = engine.transcribe_pcm_16k(&samples).unwrap_or_default();
                if res_tx.send((req_gen, text)).is_err() {
                    break;
                }
            }
        });
        Self {
            tx: req_tx,
            rx: res_rx,
            in_flight: false,
            generation: 0,
            last_len: 0,
            step_samples: stt.sample_rate() as usize,
            ansi: std::io::stderr().is_terminal(),
        }
    }

    fn poll_and_render(&mut self) {
        while let Ok((req_gen, text)) = self.rx.try_recv() {
            self.in_flight = false;
            if req_gen == self.generation && !text.is_empty() {
                if self.ansi {
                    let max_cols = std::env::var("COLUMNS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .map_or(DEFAULT_PARTIAL_COLS, |c| c.saturating_sub(6).clamp(40, 120));
                    let shown = truncate_tail_words(&text, max_cols);
                    let _ = write!(std::io::stderr(), "\r\x1b[2K... {shown}");
                } else {
                    let _ = writeln!(std::io::stderr(), "... {text}");
                }
                let _ = std::io::stderr().flush();
            }
        }
    }

    fn maybe_submit(&mut self, active: &[f32]) {
        if active.is_empty() {
            if self.last_len > 0 {
                self.reset_and_clear();
            }
            return;
        }
        if self.in_flight {
            return;
        }
        if active.len() >= self.last_len + self.step_samples {
            self.last_len = active.len();
            self.in_flight = true;
            let _ = self.tx.send((self.generation, active.to_vec()));
        }
    }

    fn reset_and_clear(&mut self) {
        self.generation += 1;
        self.last_len = 0;
        if self.ansi {
            let _ = write!(std::io::stderr(), "\r\x1b[2K");
            let _ = std::io::stderr().flush();
        }
    }
}

#[cfg(feature = "playback")]
fn run_mic(stt: &SttEngine, vad_threshold: f32, partials: bool) -> Result<()> {
    let mic = phonon_tts::capture::MicCapture::open(stt.sample_rate())?;
    let mut segmenter = phonon_tts::capture::UtteranceSegmenter::new(stt.sample_rate())
        .with_min_threshold(vad_threshold);
    let mut worker = partials.then(|| PartialWorker::spawn(stt));
    eprintln!("Listening on microphone (Ctrl+C to stop)...");

    loop {
        let chunk = mic.recv()?;
        if let Some(utterance) = segmenter.push(&chunk) {
            if let Some(w) = worker.as_mut() {
                w.reset_and_clear();
            }
            match stt.transcribe_pcm_16k(&utterance) {
                Ok(text) if !text.is_empty() => println!("{text}"),
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(error = %err, "transcription failed; still listening");
                }
            }
        } else if let Some(w) = worker.as_mut() {
            w.poll_and_render();
            w.maybe_submit(segmenter.active_buffer());
        }
    }
}

#[cfg(not(feature = "playback"))]
fn run_mic(_stt: &SttEngine, _vad_threshold: f32, _partials: bool) -> Result<()> {
    anyhow::bail!("microphone capture requires the `playback` feature")
}

#[cfg(all(test, feature = "playback"))]
mod tests {
    use super::truncate_tail_words;

    #[test]
    fn truncates_partial_tail_on_word_boundary() {
        assert_eq!(truncate_tail_words("short line", 40), "short line");
        let long = "Wake up to reality nothing ever goes as planned in this world";
        let tail = truncate_tail_words(long, 24);
        assert!(tail.chars().count() <= 24);
        assert!(tail.ends_with("world"));
        assert!(!tail.starts_with(' '));
    }
}
