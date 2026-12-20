// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-18
// Purpose: Binary entrypoint for phonon-tts.

mod cli;

use std::io::IsTerminal;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let parsed = cli::Cli::parse();
    cli::run(parsed)
}
