// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Integration tests for streaming text chunking, voice resolution, and WAV encoding.

use phonon_tts::config::resolve_voice_name;
use phonon_tts::engine::{TextChunker, encode_wav_bytes};

#[test]
fn streaming_llm_tokens_chunk_cleanly() {
    let tokens = [
        "Hello",
        " kelexine",
        ".",
        " The",
        " system",
        " is",
        " running",
        " at",
        " 99",
        ".5%",
        " efficiency",
        "!",
        " Ready",
        " for",
        " commands",
    ];
    let mut chunker = TextChunker::default();
    let mut emitted = Vec::new();

    for tok in tokens {
        emitted.extend(chunker.push(tok));
    }
    if let Some(tail) = chunker.flush() {
        emitted.push(tail);
    }

    assert_eq!(
        emitted,
        vec![
            "Hello kelexine.",
            "The system is running at 99.5% efficiency!",
            "Ready for commands"
        ]
    );
}

#[test]
fn wav_bytes_match_expected_pcm_header_fields() {
    let pcm = vec![0.0_f32; 240];
    let wav = encode_wav_bytes(&pcm, 24_000);
    let sample_rate = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    let bits_per_sample = u16::from_le_bytes([wav[34], wav[35]]);
    assert_eq!(sample_rate, 24_000);
    assert_eq!(bits_per_sample, 16);
    assert_eq!(wav.len(), 44 + 480);
}

#[test]
fn voice_aliases_resolve_cleanly() {
    assert_eq!(
        resolve_voice_name("reuben"),
        "CF0NgaMwHMMrHZn0.ba7a5a45@300"
    );
    assert_eq!(resolve_voice_name("FREYA"), "GgfEkEJtxZR7gnpy.ba7a5a45@300");
}
