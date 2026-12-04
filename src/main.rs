//! Infinite Monkey Theorem: watch a small language model solve math problems many times at
//! once, and see how more test-time compute improves its answers.
//!
//! Run: `cargo run --release` then open http://127.0.0.1:8000
//! Env: TTS_HOST, TTS_PORT, TTS_DATA (MATH-500 jsonl), TTS_DB (SQLite), TTS_MOCK_DELAY (s/word),
//! TTS_OPEN_BROWSER (0 to not open the site in the browser at start), TTS_LOG (log filter, e.g.
//! `debug`; default `info` for the app and `warn` for libraries).

use infinite_monkey::browser;
use infinite_monkey::server::{router, AppState, Config};
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

const DEFAULT_LOG: &str = "infinite_monkey=info,warn";

#[tokio::main]
async fn main() {
    let filter = EnvFilter::try_from_env("TTS_LOG").unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG));
    // Colour only on a terminal, and not on Windows, where older consoles print the escape codes.
    let ansi = std::io::IsTerminal::is_terminal(&std::io::stderr()) && !cfg!(windows);
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_ansi(ansi)
        .with_writer(std::io::stderr)
        .init();
    let host = std::env::var("TTS_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = std::env::var("TTS_PORT").unwrap_or_else(|_| "8000".into());
    let state = match AppState::new(Config::from_env()).await {
        Ok(s) => s,
        Err(e) => {
            error!("{e}");
            std::process::exit(1);
        }
    };
    let addr = format!("{host}:{port}");
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            error!("cannot listen on {addr}: {e}");
            std::process::exit(1);
        }
    };
    let url = listener.local_addr().map(browser::page_url).unwrap_or_else(|_| format!("http://{addr}/"));
    info!("Infinite Monkey Theorem is running at {url}  (Ctrl+C to stop)");
    if browser::wanted(std::env::var("TTS_OPEN_BROWSER").ok().as_deref()) {
        browser::open(&url);
    }
    let app = router(state.clone());
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
        error!("{e}");
    }
    info!("stopping");
    state.shutdown().await;
}
