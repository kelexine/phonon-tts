// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-20
// Purpose: Whole-word tech term and acronym rewrite pass for clearer TTS pronunciation.

/// `(exact_token, spoken_replacement)` entries matched strictly on word boundaries.
const TECH_PRONUNCIATIONS: &[(&str, &str)] = &[
    // CamelCase / common-case brand and project names
    ("OpenAI", "Open A I"),
    ("OPENAI", "Open A I"),
    ("Openai", "Open A I"),
    ("Gemini", "gem in eye"),
    ("GitHub", "Git Hub"),
    ("Github", "Git Hub"),
    ("HuggingFace", "Hugging Face"),
    ("FastAPI", "Fast A P I"),
    ("GraphQL", "Graph Q L"),
    ("PyTorch", "Pie Torch"),
    ("aarch64", "arm 64"),
    ("x86_64", "x 86 64"),
    // Acronyms that TTS models commonly mispronounce as words
    ("TTS", "T T S"),
    ("STT", "S T T"),
    ("ASR", "A S R"),
    ("LLM", "L L M"),
    ("LLMs", "L L Ms"),
    // Commas force distinct letter pronunciation; Phonon merges space-separated "A P I" into "AP-I".
    ("API", "A, P, I"),
    ("APIs", "A, P, Is"),
    ("CLI", "C L I"),
    ("CLIs", "C L Is"),
    ("URL", "U R L"),
    ("URLs", "U R Ls"),
    ("CPU", "C P U"),
    ("CPUs", "C P Us"),
    ("GPU", "G P U"),
    ("GPUs", "G P Us"),
    ("GGUF", "G G U F"),
    ("GGUFs", "G G U Fs"),
    ("SSE", "S S E"),
    ("VAD", "V A D"),
    ("NEON", "Neon"),
    ("AVX2", "A V X 2"),
    ("FMA", "F M A"),
    ("LTO", "L T O"),
    ("NDK", "N D K"),
    ("NDKs", "N D Ks"),
    ("SDK", "S D K"),
    ("SDKs", "S D Ks"),
    ("WAV", "wave"),
    ("WAVs", "waves"),
    ("MP3", "M P 3"),
    ("MP3s", "M P 3s"),
    ("FLAC", "flack"),
    ("M4A", "M 4 A"),
    ("Q8_0", "Q 8 0"),
];

/// Rewrite known tech terms and acronyms on word boundaries for clearer speech synthesis.
#[must_use]
pub fn rewrite_for_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut chars = text.char_indices().peekable();

    while let Some((start, ch)) = chars.next() {
        if !is_word_char(ch) {
            out.push(ch);
            continue;
        }
        let mut end = start + ch.len_utf8();
        while let Some(&(idx, next_ch)) = chars.peek() {
            if is_word_char(next_ch) {
                end = idx + next_ch.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        let token = &text[start..end];
        if let Some(replacement) = lookup_pronunciation(token) {
            out.push_str(replacement);
        } else {
            out.push_str(token);
        }
    }
    out
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn lookup_pronunciation(token: &str) -> Option<&'static str> {
    TECH_PRONUNCIATIONS
        .iter()
        .find(|&&(key, _)| key == token)
        .map(|&(_, val)| val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_tech_terms_on_word_boundaries() {
        let input = "Gemini and the OpenAI API use GGUF Q8_0 for TTS/STT on aarch64.";
        let expected =
            "gem in eye and the Open A I A, P, I use G G U F Q 8 0 for T T S/S T T on arm 64.";
        assert_eq!(rewrite_for_speech(input), expected);
    }

    #[test]
    fn rewrites_plurals_and_respects_case_and_punctuation() {
        let input = "LLMs, GPUs, SDKs, NDKs, GGUFs, WAVs, MP3s, and APIs! Not api or tts.";
        let expected = "L L Ms, G P Us, S D Ks, N D Ks, G G U Fs, waves, M P 3s, and A, P, Is! Not api or tts.";
        assert_eq!(rewrite_for_speech(input), expected);
    }

    #[test]
    fn handles_possessives_adjacent_punctuation_and_empty_input() {
        assert_eq!(rewrite_for_speech(""), "");
        assert_eq!(
            rewrite_for_speech("OpenAI's API-first TTS—and more."),
            "Open A I's A, P, I-first T T S—and more."
        );
        assert_eq!(
            rewrite_for_speech("Github and OPENAI"),
            "Git Hub and Open A I"
        );
    }

    #[test]
    fn pronunciation_table_has_no_duplicate_keys() {
        let mut seen = std::collections::HashSet::new();
        for &(key, _) in TECH_PRONUNCIATIONS {
            assert!(seen.insert(key), "duplicate pronunciation key: {key}");
        }
    }
}
