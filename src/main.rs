//! Infinite Monkey Theorem: watch a small language model solve math problems many times at
//! once, and see how more test-time compute improves its answers.
//!
//! Run: `cargo run --release` then open http://127.0.0.1:8000
//! Env: TTS_HOST, TTS_PORT, TTS_DATA (MATH-500 jsonl), TTS_DB (SQLite), TTS_MOCK_DELAY (s/word),
//! TTS_OPEN_BROWSER (0 to not open the site in the browser at start).

use infinite_monkey::browser;
use infinite_monkey::server::{router, AppState, Config};

#[tokio::main]
async fn main() {
    let host = std::env::var("TTS_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let port = std::env::var("TTS_PORT").unwrap_or_else(|_| "8000".into());
    let state = match AppState::new(Config::from_env()).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let addr = format!("{host}:{port}");
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot listen on {addr}: {e}");
            std::process::exit(1);
        }
    };
    let url = listener.local_addr().map(browser::page_url).unwrap_or_else(|_| format!("http://{addr}/"));
    println!("Infinite Monkey Theorem is running at {url}  (Ctrl+C to stop)");
    if browser::wanted(std::env::var("TTS_OPEN_BROWSER").ok().as_deref()) {
        browser::open(&url);
    }
    let app = router(state.clone());
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    if let Err(e) = axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
        eprintln!("error: {e}");
    }
    state.shutdown().await;
}
