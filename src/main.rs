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
        Err(e) => fail(&e),
    };
    let addr = format!("{host}:{port}");
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => fail(&format!(
            "cannot listen on {addr}: the port is in use. Is the app already running? Otherwise choose another port with TTS_PORT."
        )),
        Err(e) => fail(&format!("cannot listen on {addr}: {e}")),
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

/// Report a start-up error and exit. A double-clicked program gets a console window of its own
/// that closes when it exits, which would hide the error, so wait for Enter first.
fn fail(msg: &str) -> ! {
    error!("{msg}");
    if own_console() {
        eprint!(
            "
Press Enter to close this window."
        );
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    std::process::exit(1)
}

/// Whether this process is alone on its console: started by a double-click, not from a terminal.
#[cfg(windows)]
fn own_console() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    }
    let mut ids = [0u32; 2];
    // SAFETY: `ids` has room for `ids.len()` process ids; the call writes at most that many and
    // returns the total number attached (0 without a console).
    unsafe { GetConsoleProcessList(ids.as_mut_ptr(), ids.len() as u32) == 1 }
}

/// Elsewhere a program started from a file manager has no window to keep open.
#[cfg(not(windows))]
fn own_console() -> bool {
    false
}
