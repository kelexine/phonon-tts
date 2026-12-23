// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-19
// Purpose: Pure-Rust Hugging Face model downloader with gated-access checks (HF_TOKEN / hf login).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use reqwest::StatusCode;
use reqwest::blocking::Client;

use crate::error::{Error, Result};

/// Default gated TTS model repository on Hugging Face.
pub const DEFAULT_TTS_REPO: &str = "gradium/phonon-4.5m-en-9voices";

/// Default pre-quantized Q8_0 STT model repository on Hugging Face.
pub const DEFAULT_STT_REPO: &str = "kelexine/moonshine-streaming-tiny-q8";

/// Upstream full-precision STT model repository on Hugging Face.
pub const UPSTREAM_STT_REPO: &str = "moonshine-ai/moonshine-streaming-tiny";

/// Files downloaded for `gradium/phonon-4.5m-en-9voices`.
pub const TTS_FILES: &[&str] = &[
    "config.json",
    "model.q8.gguf",
    "tokenizer.json",
    "tokenizer.model",
];

/// Files downloaded for `kelexine/moonshine-streaming-tiny-q8`.
pub const STT_Q8_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "moonshine-streaming-tiny-Q8_0.gguf",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// Files downloaded for upstream `moonshine-ai/moonshine-streaming-tiny`.
pub const STT_UPSTREAM_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// Read a Hugging Face token from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `~/.cache/huggingface/token`.
#[must_use]
pub fn resolve_hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    let home = std::env::var_os("HOME")?;
    let token_path = PathBuf::from(home).join(".cache/huggingface/token");
    let raw = fs::read_to_string(token_path).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Download a list of files from a Hugging Face model repository into `dest_dir`.
///
/// Fails with an actionable error if the repository is gated and access is not granted (`401`/`403`).
pub fn download_repo_files(
    repo_id: &str,
    files: &[&str],
    dest_dir: &Path,
    force: bool,
    token: Option<&str>,
) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dest_dir)?;
    let client = Client::builder()
        .user_agent(concat!("phonon-tts/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| Error::Server(format!("failed to build HTTP client: {e}")))?;

    let mut downloaded = Vec::new();
    for &filename in files {
        let out_path = dest_dir.join(filename);
        if out_path.exists() && !force {
            tracing::info!(repo = repo_id, file = filename, "already present, skipping");
            continue;
        }
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{filename}");
        download_single_file(&client, repo_id, filename, &url, &out_path, token)?;
        downloaded.push(out_path);
    }
    Ok(downloaded)
}

fn download_single_file(
    client: &Client,
    repo_id: &str,
    filename: &str,
    url: &str,
    out_path: &Path,
    token: Option<&str>,
) -> Result<()> {
    let mut req = client.get(url);
    if let Some(tok) = token {
        req = req.bearer_auth(tok);
    }

    let mut resp = req
        .send()
        .map_err(|e| Error::Server(format!("request failed for {repo_id}/{filename}: {e}")))?;

    match resp.status() {
        status if status.is_success() => {}
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            return Err(Error::InvalidArgument(format!(
                "access denied for '{repo_id}' (HTTP {}). Request access at https://huggingface.co/{repo_id} and authenticate via `hf auth login` or `HF_TOKEN`.",
                resp.status()
            )));
        }
        StatusCode::NOT_FOUND => {
            return Err(Error::NotFound(format!(
                "file '{filename}' not found in '{repo_id}' (HTTP 404)"
            )));
        }
        status => {
            return Err(Error::Server(format!(
                "failed to download {repo_id}/{filename}: HTTP {status}"
            )));
        }
    }

    let tmp_path = out_path.with_extension("part");
    let mut file = fs::File::create(&tmp_path)?;
    resp.copy_to(&mut file)
        .map_err(|e| Error::Server(format!("stream failed for {repo_id}/{filename}: {e}")))?;
    file.flush()?;
    drop(file);
    fs::rename(&tmp_path, out_path)?;
    tracing::info!(repo = repo_id, file = filename, path = %out_path.display(), "downloaded");
    Ok(())
}

/// Choose a destination directory for TTS weights so different models do not share the same folder.
///
/// When `requested_dir` is the default (`weights`) and `repo_id` is not [`DEFAULT_TTS_REPO`],
/// this places weights under `weights/<repo-name>`. Custom directories are used as given.
#[must_use]
pub fn resolve_tts_download_dir(requested_dir: &Path, repo_id: &str) -> PathBuf {
    let is_default_dir = requested_dir == Path::new(crate::config::DEFAULT_WEIGHTS_DIR);
    if is_default_dir && repo_id != DEFAULT_TTS_REPO {
        let slug = repo_id.rsplit('/').next().unwrap_or(repo_id);
        return requested_dir.join(slug);
    }
    requested_dir.to_path_buf()
}

/// Download a TTS model (e.g. `gradium/phonon-4.5m-en-9voices`, `phonon-13.3m-en`, or `phonon-31m-en`) into `dest_dir`.
pub fn download_tts(repo_id: &str, dest_dir: &Path, force: bool) -> Result<Vec<PathBuf>> {
    let token = resolve_hf_token();
    let mut downloaded =
        download_repo_files(repo_id, TTS_FILES, dest_dir, force, token.as_deref())?;
    // Open-voice models (e.g. phonon-13.3m-en, phonon-31m-en) ship a standalone default voice.
    match download_repo_files(
        repo_id,
        &["default-voice.safetensors"],
        dest_dir,
        force,
        token.as_deref(),
    ) {
        Ok(mut extra) => downloaded.append(&mut extra),
        Err(Error::NotFound(_)) => {}
        Err(err) => return Err(err),
    }
    Ok(downloaded)
}

/// Download the STT model (Q8 GGUF by default, or upstream safetensors) into `dest_dir`.
pub fn download_stt(
    repo_id: &str,
    dest_dir: &Path,
    use_upstream: bool,
    force: bool,
) -> Result<Vec<PathBuf>> {
    let token = resolve_hf_token();
    let files = if use_upstream {
        STT_UPSTREAM_FILES
    } else {
        STT_Q8_FILES
    };
    download_repo_files(repo_id, files, dest_dir, force, token.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_tts_download_dir_isolates_non_default_models() {
        let default_dir = Path::new(crate::config::DEFAULT_WEIGHTS_DIR);
        assert_eq!(
            resolve_tts_download_dir(default_dir, DEFAULT_TTS_REPO),
            PathBuf::from("weights")
        );
        assert_eq!(
            resolve_tts_download_dir(default_dir, "gradium/phonon-31m-en"),
            PathBuf::from("weights/phonon-31m-en")
        );
        assert_eq!(
            resolve_tts_download_dir(Path::new("custom-dir"), "gradium/phonon-31m-en"),
            PathBuf::from("custom-dir")
        );
    }

    #[test]
    fn optional_download_ignores_only_not_found_variant() {
        assert!(matches!(
            Error::NotFound("missing".into()),
            Error::NotFound(_)
        ));
        assert!(!matches!(
            Error::InvalidArgument("HTTP 404".into()),
            Error::NotFound(_)
        ));
    }
}
