# phonon-tts

> Local streaming Phonon TTS + Moonshine STT engine, live audio pipe, OpenAI/WebSocket server, and voice-chat loop in pure Rust.

## What is this?
`phonon-tts` combines `ptts` (`0.9.0`) for `gradium/phonon-4.5m-en-9voices` text-to-speech with a custom pure-Rust `xn`-based runtime for `moonshine-ai/moonshine-streaming-tiny` speech-to-text. It supports pre-quantized `Q8_0` GGUF weights, multi-format audio decoding (`symphonia`), live `cpal` audio I/O, OpenAI-compatible HTTP/WebSocket endpoints, and an interactive voice-in -> LLM -> voice-out loop.

## Features
- **TTS Engine (`src/engine/`)**: Wraps `ptts::Synth` with built-in voice aliases, fast voice/text validation, whole-word tech pronunciation rewrites (`src/engine/pronounce.rs`), a streaming-safe `TextChunker` (lookahead sentence boundaries that survive any LLM tokenization, abbreviation/number/URL-safe splits, markdown/emoji/code-fence/`<think>` stripping, hard length cap), and in-memory PCM/WAV encoders.
- **Custom STT Engine (`src/stt/`)**: Pure-Rust Moonshine Streaming Tiny (CMVN/asinh/causal Conv1d frontend, 6-layer sliding-window encoder, 6-layer partial-RoPE cross-attention decoder) with AVX2/FMA and ARM NEON `dot_f32`, zero-alloc `M=1` matvec (`PHONON_THREADS` override), 20s quiet-valley chunking, n-gram repetition guard, and direct `Q8_0` GGUF loading.
- **Quantization (`quantize-stt`)**: Converts upstream `model.safetensors` (`169 MB`) into [`kelexine/moonshine-streaming-tiny-q8`](https://huggingface.co/kelexine/moonshine-streaming-tiny-q8) (`moonshine-streaming-tiny-Q8_0.gguf`, `83.61 MB`, `97/161` tensors in `Q8_0`).
- **Model Downloader (`download`)**: Pure-Rust Hugging Face downloader supporting `HF_TOKEN` / `~/.cache/huggingface/token` with clear gated-access errors for `gradium/phonon-4.5m-en-9voices`.
- **Multi-format Audio Input (`src/capture/`)**: Pure-Rust decoding of WAV, MP3, FLAC, OGG/Vorbis, and AAC/M4A via `symphonia` with 4th-order Butterworth anti-aliasing on downsample + live `cpal` 16 kHz microphone capture with RMS VAD (`200 ms` pre-roll, `850 ms` hangover).
- **OpenAI + WebSocket Server (`src/server/`)**: `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`, `GET /v1/voices`, `GET /v1/models`, `GET /health`, `GET /ws/tts`, and `GET /ws/stt`.
- **Live Voice Chat (`voice-chat`)**: Full-duplex mic -> Moonshine STT -> streaming OpenAI-compatible LLM (`llama-server`, Ollama, etc.) -> `phonon-tts` live speaker output.

## Installation
```sh
cargo build --release
```

## Downloading Models
Authenticate first if you need the gated TTS weights (`hf auth login` or `export HF_TOKEN=...`):

```sh
# Download both Phonon TTS and pre-quantized Moonshine Q8_0 GGUF
target/release/phonon-tts download all

# Or individually
target/release/phonon-tts download tts
target/release/phonon-tts download stt

# Or download upstream F32 safetensors and quantize locally
target/release/phonon-tts download stt --stt-upstream
target/release/phonon-tts quantize-stt
```

## Usage

### List built-in voices
```sh
target/release/phonon-tts voices
```

### Speak live or write a WAV file
```sh
target/release/phonon-tts say --voice Harper "Hello from Phonon."
target/release/phonon-tts say --voice Sterling "$(cat artifacts/Madara-speech.txt)"
target/release/phonon-tts say "Hello from Phonon." -o out.wav
```

### Transcribe audio files or live microphone
```sh
target/release/phonon-tts transcribe --stt-quant q8 path/to/audio.mp3
target/release/phonon-tts transcribe --mic --stt-quant q8
```

Notes: the mic VAD adapts to ambient noise. It tracks the room's noise floor (the minimum level over the last 3 s) and requires speech to start at about 3x that floor and to stay above about 2x it, never below `--vad-threshold` (default `0.004` RMS). Use `RUST_LOG=debug` to watch the live level, floor and thresholds, and raise `--vad-threshold` for a microphone with constant hiss. The floor is frozen while an utterance is open, so long speech cannot raise it and cut itself off. Utterances are capped at 20 s, with the cut placed at the quietest point of the last two seconds and the tail carried into the next segment; if the audio never paused during those 20 s, it is treated as steady noise and the floor is re-learned from it. An energy VAD cannot tell speech from a loud non-speech burst (a passing motorbike); such bursts may still produce a spurious transcript.

### Stream from stdin / LLM pipe
```sh
printf "Hello kelexine. This speaks sentence by sentence.\n/voice Harper\nNow in Harper's voice.\n" \
  | target/release/phonon-tts pipe

# Replay the 9-voice local vs cloud debate sample
target/release/phonon-tts pipe < artifacts/local-vs-cloud-debate.txt
```

### Full-duplex voice chat
```sh
target/release/phonon-tts voice-chat \
  --llm-url http://127.0.0.1:8081/v1/chat/completions \
  --model local-model \
  --voice Harper
```

Notes: `--max-history N` (default `24`, `0` = unlimited) bounds the context sent to the LLM while always keeping the system prompt. Reasoning from thinking models (`<think>…</think>`) is printed dimmed and italic on a color terminal (plain when piped or when `NO_COLOR` is set) and is never spoken. Microphone audio captured while the assistant speaks is discarded after playback (plus a short tail guard), so the assistant never answers its own voice. The loop is half-duplex: it does not listen for interruptions while speaking.

### Start OpenAI + WebSocket server
```sh
target/release/phonon-tts serve --host 127.0.0.1 --port 8080
```

```sh
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from the local OpenAI endpoint.","voice":"Tilly","response_format":"wav"}' \
  --output speech.wav

curl -s -F "file=@speech.wav" http://127.0.0.1:8080/v1/audio/transcriptions
```

Uploads to `/v1/audio/transcriptions` are limited to 64 MiB (larger bodies get `413`).

### Streaming STT over WebSocket (`/ws/stt`)
Send 16 kHz mono `i16` little-endian PCM as binary frames (any frame size, odd lengths included). Events come back as JSON text messages:

| Event | Meaning |
|---|---|
| `{"event":"ready","sample_rate":16000}` | Sent once after connecting. |
| `{"event":"partial","text":"..."}` | Rolling hypothesis for the open segment, roughly once per second of audio. |
| `{"event":"final","text":"..."}` | One finished segment. |
| `{"event":"flushed"}` | Acknowledges a `flush` command. |
| `{"event":"error","message":"..."}` | The STT engine is unavailable. |

Audio is cut into segments of at most 20 s at quiet points and every segment gets its own `final`, so join `final` texts with a space (a hyphenated word can land on a cut). Send the text message `flush` (or `{"flush": true}`) to finish the open segment: every `final` owed for audio sent before the command arrives first, then exactly one `flushed`, even if nothing was left to flush. Closing the socket flushes any remaining audio as a last `final`.

## Architecture
- `src/engine/`: `ptts::Synth` wrapper, voice validation/aliases, `TextChunker`, PCM/WAV encoders.
- `src/stt/`: Custom pure-Rust Moonshine Streaming Tiny runtime + `Q8_0` GGUF writer/loader.
- `src/capture/split.rs`: quiet-point search shared by the STT chunker, the `/ws/stt` segmenter and the mic VAD.
- `src/download.rs`: Hugging Face model downloader with gated-access diagnostics.
- `src/llm/`: pure, I/O-free SSE line buffering and OpenAI-compatible delta parsing used by `voice-chat`.
- `src/resample.rs`: stateful streaming linear resampler with 4th-order Butterworth anti-aliasing (`LowPass4`) when downsampling.
- `src/playback/`: `cpal` 24 kHz live audio output sink (`playback` feature).
- `src/capture/`: `symphonia` multi-format decoder (`stt` feature) + `cpal` 16 kHz mic capture (`playback` feature).
- `src/server/`: `axum` OpenAI HTTP + `/ws/tts` + `/ws/stt` WebSocket server (`server` feature).
- `src/cli/`: `download`, `quantize-stt`, `say`, `pipe`, `transcribe`, `voice-chat`, `serve`, and `voices`.

## License
Code in this repository is licensed under `MIT OR Apache-2.0`.
- `gradium/phonon-4.5m-en-9voices` weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only).
- `moonshine-ai/moonshine-streaming-tiny` and [`kelexine/moonshine-streaming-tiny-q8`](https://huggingface.co/kelexine/moonshine-streaming-tiny-q8) are licensed under the **MIT License**.

## History Note

> **Risk of force-push:** Rewriting published history invalidates old commit hashes in existing clones, forks, and open PRs. Re-syncing with `git reset --hard origin/main` permanently discards local uncommitted changes and any unpushed commits on `main`. Save local work to a branch or stash before resetting.

If you have an existing clone or fork, re-sync with:
```sh
git fetch origin && git reset --hard origin/main
```
