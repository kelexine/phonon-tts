---
license: cc-by-nc-4.0
language:
  - en
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - tts
  - streaming
  - on-device
  - phonon
---

# phonon-4.5m English

**High-quality Text-to-Speech, on your device.**

phonon-4.5m is a text-to-speech model from the Phonon family.
It turns text into natural 24 kHz speech in English.
It streams audio while it is still generating, and it is small enough to run
in a browser tab, on a phone, or on a laptop CPU.

Phonon is developed by [Gradium](https://gradium.ai) and builds on
[Pocket TTS](https://github.com/kyutai-labs/pocket-tts).

[Try it in your browser](https://huggingface.co/spaces/gradium/phonon) · [All Phonon models](https://huggingface.co/collections/gradium/phonon) · [Runtime on GitHub](https://github.com/gradium-ai/xn-ptts) · [Python](https://pypi.org/project/ptts/) · [Browser](https://www.npmjs.com/package/phonon-tts) · [Discord](https://discord.gg/T85yt8kD33)


## Model details

- **Model type:** text-to-speech. A flow-matching transformer predicts audio latents from the text one 80 ms frame at a time, and the Mimi codec's decoder turns them into audio.
- **Parameters:** 4.5M (excluding the audio tokenizer)
- **Weights file:** `model.q8.gguf`, 11.5 MB (8-bit quantized)
- **Languages:** English
- **Output:** mono, 24 kHz
- **License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## The Phonon family

| Model | Parameters | q8 weights | Languages | License |
|---|---|---:|---|---|
| [phonon-4.5m-en-9voices](https://huggingface.co/gradium/phonon-4.5m-en-9voices) | 4.5m | 11.5 MB | English, 9 built-in voices | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-6.8m-en](https://huggingface.co/gradium/phonon-6.8m-en) | 6.8m | 14.6 MB | English | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-13.3m-en](https://huggingface.co/gradium/phonon-13.3m-en) | 13.3m | 22.1 MB | English | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en) | 31m | 64.5 MB | English | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [phonon-40m-en](https://huggingface.co/gradium/phonon-40m-en) | 40m | 74.6 MB | English | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-fr](https://huggingface.co/gradium/phonon-40m-fr) | 40m | 74.6 MB | French | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-de](https://huggingface.co/gradium/phonon-40m-de) | 40m | 74.6 MB | German | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-es](https://huggingface.co/gradium/phonon-40m-es) | 40m | 74.6 MB | Spanish | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-pt](https://huggingface.co/gradium/phonon-40m-pt) | 40m | 74.6 MB | Portuguese | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-ar](https://huggingface.co/gradium/phonon-40m-ar) | 40m | 74.6 MB | Arabic | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-nl](https://huggingface.co/gradium/phonon-40m-nl) | 40m | 74.6 MB | Dutch | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-fi](https://huggingface.co/gradium/phonon-40m-fi) | 40m | 74.6 MB | Finnish | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-hi](https://huggingface.co/gradium/phonon-40m-hi) | 40m | 74.6 MB | Hindi | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-it](https://huggingface.co/gradium/phonon-40m-it) | 40m | 74.6 MB | Italian | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-ja](https://huggingface.co/gradium/phonon-40m-ja) | 40m | 74.6 MB | Japanese | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-ko](https://huggingface.co/gradium/phonon-40m-ko) | 40m | 74.6 MB | Korean | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-no](https://huggingface.co/gradium/phonon-40m-no) | 40m | 74.6 MB | Norwegian | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-pl](https://huggingface.co/gradium/phonon-40m-pl) | 40m | 74.6 MB | Polish | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-sv](https://huggingface.co/gradium/phonon-40m-sv) | 40m | 74.6 MB | Swedish | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [phonon-40m-multilingual](https://huggingface.co/gradium/phonon-40m-multilingual) | 40m | 74.6 MB | English, French, German, Spanish, Portuguese | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

All of them run on the same runtime and use the same file layout, so switching models means changing the repo ID.

## Quickstart

Every runtime names this model as `hf://gradium/phonon-4.5m-en-9voices`, and takes `lang`, which selects how text is normalized (numbers, symbols, dates). This model speaks English, so use `en`.

### Command line

```sh
uvx ptts --model hf://gradium/phonon-4.5m-en-9voices --lang en --quant q8 \
  "Hello from Phonon." -o speech.wav
```

`uvx` runs the Python package's command without installing it. The standalone `ptts` binary from [GitHub Releases](https://github.com/gradium-ai/xn-ptts/releases) or Homebrew (`brew install gradium-ai/tap/ptts`) takes the same flags. It speaks with the default voice, Tilly; `--voice Harper` picks another of its nine built-in voices (see [Voices](#voices)).

### Python

```sh
pip install ptts
```

```python
import ptts

tts = ptts.TTS("hf://gradium/phonon-4.5m-en-9voices", lang="en", quant="q8")
tts.save("speech.wav", "Hello from Phonon.")  # voice="Harper" picks another voice

# Or stream: chunks arrive while the rest is still being generated.
with tts.stream("Speech can start playing right away.") as audio:
    for pcm in audio:
        ...  # float32 chunks at audio.sample_rate
```

### Other platforms

| Platform | Guide |
|---|---|
| Python scripts and backends | [`ptts` on PyPI](https://pypi.org/project/ptts/) · [Python guide](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-pyo3/README.md) |
| Web apps, in the browser | [`phonon-tts` on npm](https://www.npmjs.com/package/phonon-tts) · [Browser guide](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-wasm/js/README.md) |
| iPhone, iPad and Mac apps (Core ML) | [Swift guide](https://github.com/gradium-ai/xn-ptts/blob/main/ios/PhononTTS/README.md) |
| Android apps | [Android guide](https://github.com/gradium-ai/xn-ptts/blob/main/android/README.md) · [Snapdragon NPU preview](https://github.com/gradium-ai/xn-ptts/blob/main/qnn/android/README.md) |
| Android system voice, for TalkBack and every app that uses `TextToSpeech` | [Android TTS engine](https://github.com/gradium-ai/xn-ptts/blob/main/android/tts-engine/README.md) |
| Server with an OpenAI-compatible API (Docker) | [Server guide](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-openai-server/README.md) |
| Home Assistant | [Home Assistant setup](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-openai-server/README.md#home-assistant) |
| Streaming over WebSocket | [WebSocket server](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-ws-server/README.md) |
| Rust | [`ptts` on crates.io](https://crates.io/crates/ptts) · [Rust guide](https://github.com/gradium-ai/xn-ptts/blob/main/ptts/README.md) |
| C and C++ | [`ptts.h`](https://github.com/gradium-ai/xn-ptts/blob/main/ptts-ffi/include/ptts.h) |

## Voices

This model speaks only its nine built-in voices; it does not take a voice file or clone a voice. Tilly is the default. Pick another by name: `--voice Harper` on the command line, `voice="Harper"` in Python, or the `voice` of a request to the servers. Names need ptts 0.9.0 or later; the `voice_name` value in the table works everywhere, also as `--condition voice_name=VALUE`. The browser package takes the value as `conditions: { voice_name: VALUE }`.

| Name | `voice_name` value | Gender |
|---|---|---|
| Tilly (default) | `4rdlkbxRv4m3UQTW.ba7a5a45@300` | female |
| Reuben | `CF0NgaMwHMMrHZn0.ba7a5a45@300` | male |
| Sterling | `6MFfc37kq0sBjBjy.ba7a5a45@300` | male |
| Russell | `_6Aslh2DxfmnRLmP.ba7a5a45@300` | male |
| Toby | `dME3IWyZBvmh1n1q.ba7a5a45@300` | male |
| Harper | `4SZHfMpw-p46Ywgs.ba7a5a45@300` | female |
| Marlowe | `Bla6SbVMczYnOhfK.ba7a5a45@300` | female |
| Brooklyn | `D6COLz20Hw7uh3UK.ba7a5a45@300` | female |
| Freya | `GgfEkEJtxZR7gnpy.ba7a5a45@300` | female |

## Intended use

Phonon is made for applications that speak on the user's device: offline and private
assistants, screen readers and other accessibility tools, games, and interactive apps that
cannot wait for a cloud round trip. It also runs as a local server with an OpenAI-compatible
API and as a voice for Home Assistant.

### Limitations

- The model speaks only the languages above. Text in other languages is read with the wrong
  pronunciation.
- Text is normalized before synthesis (numbers, currency, dates, emails and so on), and that
  step needs the right language. Choose `lang` to match the text.
- Very long inputs are split into sentences and spoken one after the other, so prosody does not
  carry across the whole text.

### Responsible use

Do not use Phonon to impersonate a real person, to deceive listeners about who is speaking, or
to clone a voice without the speaker's consent. Tell listeners when speech is synthetic where
that matters to them.

## License

The weights, tokenizer and voices in this repository are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which does not allow commercial use. The runtime is a separate project, licensed MIT OR Apache-2.0.
