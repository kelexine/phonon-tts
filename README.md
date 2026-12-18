# phonon-tts

> Local streaming Phonon TTS engine, live audio pipe, and OpenAI + WebSocket server in pure Rust.

## What is this?
`phonon-tts` wraps the `ptts` (`0.9.0`) runtime for `gradium/phonon-4.5m-en-9voices` into a modular Rust library, live CLI/pipe player, and local HTTP + WebSocket server. It runs on CPU out of the box with 8-bit quantized weights (`weights/model.q8.gguf`, 11.5 MB) and streams 24 kHz mono speech as it is generated.

## Features
- **Pure-Rust library (`phonon_tts`)**: `TtsEngine` + `TextChunker` for incremental LLM/agent token streaming.
- **Live audio playback (`cpal`)**: Cross-platform streaming playback with automatic sample-rate adaptation.
- **Streaming `pipe` mode**: Pipe any LLM CLI or agent stdout directly into `phonon-tts pipe` and hear speech on the fly.
- **OpenAI-compatible HTTP server**: `POST /v1/audio/speech` (`wav` / `pcm`), `GET /v1/voices`, `GET /v1/models`, `GET /health`.
- **Bidirectional WebSocket (`/ws/tts`)**: Stream text deltas in, receive binary 16-bit LE PCM frames out.

## Installation
```sh
cargo build --release
```

Model weights live in `weights/` (already populated from `gradium/phonon-4.5m-en-9voices`).

## Usage

### List built-in voices
```sh
cargo run --release -- voices
```

### Speak live or write a WAV file
```sh
cargo run --release -- say --voice Harper "Hello from Phonon."
cargo run --release -- say "Hello from Phonon." -o out.wav
```

### Stream from stdin / LLM pipe
```sh
printf "Hello kelexine. This speaks sentence by sentence.\n/voice Harper\nNow in Harper's voice.\n" \
  | cargo run --release -- pipe
```

### Start OpenAI + WebSocket server
```sh
cargo run --release -- serve --host 127.0.0.1 --port 8080
```

```sh
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from the local OpenAI endpoint.","voice":"Tilly","response_format":"wav"}' \
  --output speech.wav
```

## Architecture
- `src/engine/`: `ptts::Synth` wrapper, voice alias registration, `TextChunker`, PCM/WAV encoders.
- `src/playback/`: `cpal` real-time audio sink (gated by `playback` feature).
- `src/server/`: `axum` OpenAI HTTP + `/ws/tts` WebSocket server (gated by `server` feature).
- `src/cli/`: `say`, `pipe`, `serve`, and `voices` subcommands.

## License
Code in this repository is licensed under `MIT OR Apache-2.0`. The `gradium/phonon-4.5m-en-9voices` model weights in `weights/` are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only).
