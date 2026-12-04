//! The local web app: serves the UI, streams live runs over a WebSocket, and runs benchmarks.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use sha1::{Digest, Sha1};
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::backend::Backend;
use crate::bench::{lock_for, BenchConfig, BenchRunner, ResumeError};
use crate::colab::ColabBackend;
use crate::data::{parse_math500, read_math500, MATH500_URL};
use crate::methods::beam::{run_beam, BeamOptions};
use crate::methods::{run_revisions, run_sampling, RunContext, Vote};
use crate::metrics::{compute_optimal, curves, level_table, mean, py_round, BASELINE};
use crate::mock::MockBackend;
use crate::schema::{round_to, Error, Question, Sampling};
use crate::store::{Run, Store};

const METHODS: [&str; 4] = ["majority", "bon", "beam", "revisions"];

/// Where the app keeps its files. Read from TTS_DATA, TTS_DB, TTS_MOCK_DELAY and
/// TTS_ALLOWED_HOSTS.
#[derive(Debug, Clone)]
pub struct Config {
    /// MATH-500 JSON lines; downloaded on first start if missing.
    pub data: PathBuf,
    /// The SQLite database.
    pub db: PathBuf,
    /// Seconds per streamed word for the fake model.
    pub mock_delay: f64,
    /// Host names, besides IP addresses and localhost, the site may be reached by.
    pub allowed_hosts: Vec<String>,
}

impl Config {
    pub fn from_env() -> Self {
        let var = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
        Config {
            data: var("TTS_DATA", "data/math500.jsonl").into(),
            db: var("TTS_DB", "runs/tts.db").into(),
            mock_delay: var("TTS_MOCK_DELAY", "0.02").parse().unwrap_or(0.02),
            allowed_hosts: var("TTS_ALLOWED_HOSTS", "")
                .split(',')
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty())
                .collect(),
        }
    }
}

pub struct AppState {
    pub questions: Arc<Vec<Question>>,
    by_id: HashMap<String, Question>,
    levels: HashMap<String, i64>,
    backend: RwLock<Arc<dyn Backend>>,
    pub store: Arc<Store>,
    pub bench: Arc<BenchRunner>,
    sampling: Sampling,
    mock_delay: f64,
    allowed_hosts: Vec<String>,
}

type AppResult<T> = Result<T, ApiError>;

/// An error response: `{"detail": ...}` with a status code, as FastAPI sends them.
pub struct ApiError(StatusCode, Value);

impl ApiError {
    fn new(code: StatusCode, detail: impl Into<String>) -> Self {
        ApiError(code, json!({"detail": detail.into()}))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if self.0.is_server_error() {
            warn!(status = self.0.as_u16(), "{}", self.1);
        }
        (self.0, Json(self.1)).into_response()
    }
}

/// Load MATH-500, downloading it on first use.
async fn load_questions(path: &std::path::Path) -> Result<Vec<Question>, String> {
    if !path.exists() {
        info!("downloading MATH-500 to {}", path.display());
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let client = reqwest::Client::builder().timeout(Duration::from_secs(60)).build().map_err(|e| e.to_string())?;
        let text = client
            .get(MATH500_URL)
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .map_err(|e| format!("downloading MATH-500: {e}"))?
            .text()
            .await
            .map_err(|e| format!("downloading MATH-500: {e}"))?;
        parse_math500(&text)?;
        std::fs::write(path, &text).map_err(|e| e.to_string())?;
    }
    read_math500(path)
}

impl AppState {
    pub async fn new(cfg: Config) -> Result<Arc<AppState>, String> {
        let questions = Arc::new(load_questions(&cfg.data).await?);
        info!("{} questions from {}", questions.len(), cfg.data.display());
        let store = Arc::new(Store::open(&cfg.db).map_err(|e| format!("{}: {e}", cfg.db.display()))?);
        info!("results in {}", cfg.db.display());
        // Runs interrupted by a restart can be resumed.
        for run in store.list_runs("bench").map_err(|e| e.to_string())? {
            if run.status == "running" {
                info!(
                    run = run.id,
                    "bench was running when the app last stopped; marked stopped, resume it from the UI"
                );
                let _ = store.set_status(run.id, "stopped");
            }
        }
        let sampling = Sampling::default();
        let backend: Arc<dyn Backend> = Arc::new(MockBackend::new(questions.clone()).with_delay(cfg.mock_delay));
        Ok(Arc::new(AppState {
            by_id: questions.iter().map(|q| (q.id.clone(), q.clone())).collect(),
            levels: questions.iter().map(|q| (q.id.clone(), q.level)).collect(),
            bench: BenchRunner::new(store.clone(), questions.clone(), sampling),
            questions,
            backend: RwLock::new(backend),
            store,
            sampling,
            mock_delay: cfg.mock_delay,
            allowed_hosts: cfg.allowed_hosts,
        }))
    }

    pub fn backend(&self) -> Arc<dyn Backend> {
        self.backend.read().unwrap().clone()
    }

    /// Swap in a new backend and close the old one.
    pub async fn set_backend(&self, new: Arc<dyn Backend>) {
        let old = std::mem::replace(&mut *self.backend.write().unwrap(), new);
        old.close().await;
    }

    pub async fn shutdown(&self) {
        self.backend().close().await;
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/static/{*path}", get(asset))
        .route("/api/backend", get(get_backend).post(set_backend))
        .route("/api/questions", get(questions))
        .route("/ws/live", get(live))
        .route("/api/bench", post(start_bench))
        .route("/api/bench/{id}/resume", post(resume_bench))
        .route("/api/bench/{id}/stop", post(stop_bench))
        .route("/api/bench/{id}/metrics", get(bench_metrics))
        .route("/api/bench/{id}/export.csv", get(export_csv))
        .route("/api/bench/{id}/export.json", get(export_json))
        .route("/api/runs", get(runs))
        .layer(middleware::from_fn(refuse_cross_site_writes))
        .layer(middleware::from_fn_with_state(state.clone(), refuse_unknown_hosts))
        .with_state(state)
}

// -- UI --------------------------------------------------------------------------------------

/// The UI is compiled into the binary, so the app is a single file.
const ASSETS: [(&str, &str, &str); 6] = [
    ("index.html", "text/html; charset=utf-8", include_str!("../web/index.html")),
    ("app.js", "text/javascript; charset=utf-8", include_str!("../web/app.js")),
    ("live.js", "text/javascript; charset=utf-8", include_str!("../web/live.js")),
    ("bench.js", "text/javascript; charset=utf-8", include_str!("../web/bench.js")),
    ("beamtree.js", "text/javascript; charset=utf-8", include_str!("../web/beamtree.js")),
    ("styles.css", "text/css; charset=utf-8", include_str!("../web/styles.css")),
];

fn serve_asset(name: &str) -> Response {
    match ASSETS.iter().find(|(n, _, _)| *n == name) {
        // Browsers revalidate the UI files so an update is never hidden behind a stale cache.
        Some((_, mime, body)) => {
            ([(header::CONTENT_TYPE, *mime), (header::CACHE_CONTROL, "no-cache")], *body).into_response()
        }
        None => ApiError::new(StatusCode::NOT_FOUND, "Not Found").into_response(),
    }
}

async fn index() -> Response {
    serve_asset("index.html")
}

async fn asset(Path(path): Path<String>) -> Response {
    serve_asset(&path)
}

/// Browsers send Origin on cross-site requests; non-browser clients (curl, tests) don't. A
/// request is allowed when it has no Origin or the Origin is this app itself.
pub fn same_origin(origin: Option<&str>, host: Option<&str>) -> bool {
    let Some(origin) = origin.filter(|o| !o.is_empty()) else { return true };
    let netloc = origin.split_once("://").map_or("", |(_, rest)| rest.split('/').next().unwrap_or(""));
    netloc == host.unwrap_or("")
}

/// DNS rebinding: a website can point its own domain at 127.0.0.1, and the browser then treats
/// this app as part of that site, so Origin matches Host and the check above passes. Such a
/// request always names a domain in Host, so only IP addresses, localhost and the names in
/// TTS_ALLOWED_HOSTS are served.
pub fn host_allowed(host: Option<&str>, extra: &[String]) -> bool {
    let Some(host) = host else { return true };
    if host.starts_with('[') {
        return host.split(']').next().and_then(|ip| ip[1..].parse::<std::net::Ipv6Addr>().ok()).is_some();
    }
    let name = host.rsplit_once(':').map_or(host, |(name, _)| name).to_ascii_lowercase();
    name.parse::<std::net::Ipv4Addr>().is_ok()
        || name == "localhost"
        || name.ends_with(".localhost")
        || extra.contains(&name)
}

async fn refuse_unknown_hosts(State(st): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if !host_allowed(header_str(req.headers(), header::HOST), &st.allowed_hosts) {
        let msg = "unknown host name; to serve this site under it, add it to TTS_ALLOWED_HOSTS";
        warn!(host = ?header_str(req.headers(), header::HOST).unwrap_or(""), path = req.uri().path(), "refused: {msg}");
        return ApiError::new(StatusCode::FORBIDDEN, msg).into_response();
    }
    next.run(req).await
}

fn header_str(h: &HeaderMap, name: header::HeaderName) -> Option<&str> {
    h.get(name).and_then(|v| v.to_str().ok())
}

/// Another website open in the browser must not start runs on the GPU or stop benches.
async fn refuse_cross_site_writes(req: Request, next: Next) -> Response {
    let safe = matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let h = req.headers();
    if !safe && !same_origin(header_str(h, header::ORIGIN), header_str(h, header::HOST)) {
        warn!(origin = ?header_str(h, header::ORIGIN).unwrap_or(""), path = req.uri().path(), "refused a cross-site request");
        return ApiError::new(StatusCode::FORBIDDEN, "cross-site request refused").into_response();
    }
    next.run(req).await
}

// -- backend ---------------------------------------------------------------------------------

fn backend_view(be: &Arc<dyn Backend>) -> Value {
    json!({"kind": be.kind(), "connected": be.connected(), "info": be.info()})
}

/// Bring a dropped Colab socket back with the saved URL and token; true if connected.
async fn reconnect(be: &Arc<dyn Backend>) -> bool {
    be.connected() || be.ensure_connected().await
}

async fn get_backend(State(st): State<Arc<AppState>>) -> Json<Value> {
    let be = st.backend();
    // A status check shouldn't hang on a dead tunnel; the reconnect keeps going in the background.
    let attempt = tokio::spawn({
        let be = be.clone();
        async move { reconnect(&be).await }
    });
    let _ = tokio::time::timeout(Duration::from_secs(5), attempt).await;
    Json(backend_view(&be))
}

#[derive(Deserialize)]
struct BackendRequest {
    kind: String,
    url: Option<String>,
    token: Option<String>,
}

async fn set_backend(State(st): State<Arc<AppState>>, body: Bytes) -> AppResult<Json<Value>> {
    let req: BackendRequest = parse_body(&body)?;
    let new: Arc<dyn Backend> = match req.kind.as_str() {
        "mock" => Arc::new(MockBackend::new(st.questions.clone()).with_delay(st.mock_delay)),
        "colab" => {
            let (Some(url), Some(token)) = (req.url.filter(|u| !u.is_empty()), req.token.filter(|t| !t.is_empty()))
            else {
                return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "url and token are required"));
            };
            let be = ColabBackend::new(&url, &token);
            be.connect().await.map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, e.to_string()))?;
            Arc::new(be)
        }
        other => {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("kind must be 'colab' or 'mock', not {other:?}"),
            ))
        }
    };
    st.set_backend(new.clone()).await;
    let info = new.info();
    let gpu = info.get("gpu").and_then(Value::as_str).unwrap_or("-");
    info!(gpu, "switched to the {} backend", new.kind());
    Ok(Json(backend_view(&new)))
}

/// Parse a JSON body; anything malformed is a 422 with FastAPI's error shape.
fn parse_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> AppResult<T> {
    let body = if body.iter().all(u8::is_ascii_whitespace) { b"{}".as_slice() } else { body };
    serde_json::from_slice(body).map_err(|e| {
        ApiError(StatusCode::UNPROCESSABLE_ENTITY, json!({"detail": [{"loc": ["body"], "msg": e.to_string()}]}))
    })
}

// -- questions -------------------------------------------------------------------------------

#[derive(Deserialize)]
struct LevelQuery {
    level: Option<i64>,
}

async fn questions(State(st): State<Arc<AppState>>, Query(q): Query<LevelQuery>) -> Json<Vec<Question>> {
    Json(st.questions.iter().filter(|x| q.level.is_none_or(|l| x.level == l)).cloned().collect())
}

// -- live ------------------------------------------------------------------------------------

fn resolve_question(st: &AppState, msg: &Value) -> Result<Question, Error> {
    if let Some(custom) = msg.get("custom").filter(|c| !c.is_null()) {
        let text = |k: &str| match custom.get(k) {
            Some(Value::String(s)) => s.trim().to_string(),
            Some(Value::Null) | None => String::new(),
            Some(v) => v.to_string(),
        };
        let (problem, answer) = (text("problem"), text("answer"));
        if problem.is_empty() || answer.is_empty() {
            return Err(Error::Invalid("custom questions need a problem and an expected answer".into()));
        }
        let id = format!("custom-{}", &hex::encode(Sha1::digest(problem.as_bytes()))[..10]);
        return Ok(Question { id, problem, answer, level: 0, subject: "custom".into() });
    }
    let id = match msg.get("question_id") {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "None".into(),
    };
    st.by_id.get(&id).cloned().ok_or_else(|| Error::Invalid("unknown question".into()))
}

fn budget_of(msg: &Value) -> Result<usize, Error> {
    let bad = || Error::Invalid("budget must be a whole number".into());
    match msg.get("budget") {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(n)) => n.as_i64().ok_or_else(bad).map(|b| b.max(0) as usize),
        Some(Value::String(s)) => s.trim().parse::<i64>().map(|b| b.max(0) as usize).map_err(|_| bad()),
        Some(_) => Err(bad()),
    }
}

async fn live_run(st: Arc<AppState>, msg: Value, tx: UnboundedSender<Value>) {
    if let Err(e) = live_run_inner(&st, &msg, &tx).await {
        warn!("live run failed: {e}");
        // Never leave the UI waiting on a run that died.
        let _ = tx.send(json!({"type": "error", "message": e.to_string()}));
    }
}

async fn live_run_inner(st: &AppState, msg: &Value, tx: &UnboundedSender<Value>) -> Result<(), Error> {
    let q = resolve_question(st, msg)?;
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let budget = budget_of(msg)?;
    if !METHODS.contains(&method) {
        let shown = msg.get("method").map_or("None".to_string(), |m| m.to_string().replace('"', "'"));
        return Err(Error::Invalid(format!("unknown method {shown}")));
    }
    let backend = st.backend();
    let ctx = RunContext { backend: backend.clone(), sampling: st.sampling, events: Some(tx.clone()), stream: true };
    let result = match method {
        "majority" => run_sampling(&ctx, &q, budget, Vote::Majority).await?,
        "bon" => run_sampling(&ctx, &q, budget, Vote::BestOfN).await?,
        "beam" => run_beam(&ctx, &q, budget, BeamOptions::default()).await?,
        _ => run_revisions(&ctx, &q, budget).await?,
    };
    let config = json!({"question_id": q.id, "method": method, "budget": budget, "mock": backend.is_mock(),
                        "final_answer": result.final_answer, "correct": result.correct});
    let db = |e: rusqlite::Error| Error::Internal(format!("database: {e}"));
    let lock = lock_for(&backend.info(), &st.sampling);
    let (qid, method) = (q.id.clone(), method.to_string());
    st.store
        .call(move |s| {
            let run_id = s.create_run("live", &config, &lock)?;
            s.set_status(run_id, "done")?;
            s.add_samples(run_id, &qid, &method, budget as i64, &result.samples)
        })
        .await
        .map_err(db)
}

async fn live(State(st): State<Arc<AppState>>, headers: HeaderMap, ws: WebSocketUpgrade) -> Response {
    if !same_origin(header_str(&headers, header::ORIGIN), header_str(&headers, header::HOST)) {
        warn!(origin = ?header_str(&headers, header::ORIGIN).unwrap_or(""), "refused a cross-site live socket");
        return ApiError::new(StatusCode::FORBIDDEN, "cross-site request refused").into_response();
    }
    ws.on_upgrade(move |socket| live_socket(st, socket))
}

async fn cancel(task: &mut Option<JoinHandle<()>>) {
    if let Some(h) = task.take() {
        if !h.is_finished() {
            h.abort();
            let _ = h.await;
        }
    }
}

async fn live_socket(st: Arc<AppState>, socket: WebSocket) {
    let (mut sink, mut incoming) = socket.split();
    let (tx, mut rx) = unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            if sink.send(Message::Text(ev.to_string().into())).await.is_err() {
                break;
            }
        }
    });
    let mut task: Option<JoinHandle<()>> = None;
    while let Some(Ok(msg)) = incoming.next().await {
        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => break,
            _ => continue,
        };
        let Ok(msg) = serde_json::from_str::<Value>(&text) else { continue };
        match msg.get("op").and_then(Value::as_str) {
            Some("run") => {
                cancel(&mut task).await;
                task = Some(tokio::spawn(live_run(st.clone(), msg, tx.clone())));
            }
            Some("stop") => {
                cancel(&mut task).await;
                let _ = tx.send(json!({"type": "stopped"}));
            }
            _ => {}
        }
    }
    cancel(&mut task).await;
    drop(tx);
    writer.abort();
}

// -- bench -----------------------------------------------------------------------------------

async fn require_run(st: &AppState, id: i64) -> AppResult<Run> {
    match st.store.call(move |s| s.get_run(id)).await {
        Ok(Some(run)) if run.kind == "bench" => Ok(run),
        _ => Err(ApiError::new(StatusCode::NOT_FOUND, "no such bench run")),
    }
}

async fn require_connected(be: &Arc<dyn Backend>) -> AppResult<()> {
    if reconnect(be).await {
        return Ok(());
    }
    Err(ApiError::new(StatusCode::CONFLICT, "backend is not connected - is the Colab notebook still running?"))
}

async fn progress(st: &AppState, id: i64) -> Value {
    st.bench.progress(id).await.unwrap_or(Value::Null)
}

async fn start_bench(State(st): State<Arc<AppState>>, body: Bytes) -> AppResult<Json<Value>> {
    let cfg: BenchConfig = parse_body(&body)?;
    let errs = cfg.validate();
    if !errs.is_empty() {
        let detail: Vec<Value> = errs
            .into_iter()
            .map(|(field, msg)| json!({"loc": ["body", field], "msg": format!("Value error, {msg}"), "type": "value_error"}))
            .collect();
        return Err(ApiError(StatusCode::UNPROCESSABLE_ENTITY, json!({"detail": detail})));
    }
    let be = st.backend();
    require_connected(&be).await?;
    let run_id =
        st.bench.start(cfg, be).await.map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({"run_id": run_id})))
}

async fn resume_bench(State(st): State<Arc<AppState>>, Path(id): Path<i64>) -> AppResult<Json<Value>> {
    require_run(&st, id).await?;
    let be = st.backend();
    require_connected(&be).await?;
    match st.bench.resume(id, be).await {
        Ok(()) => Ok(Json(progress(&st, id).await)),
        Err(e @ ResumeError::ConfigMismatch(_)) => {
            let ResumeError::ConfigMismatch(keys) = &e else { unreachable!() };
            Err(ApiError(StatusCode::CONFLICT, json!({"detail": e.to_string(), "keys": keys})))
        }
        Err(ResumeError::NotFound) => Err(ApiError::new(StatusCode::NOT_FOUND, "no such bench run")),
    }
}

async fn stop_bench(State(st): State<Arc<AppState>>, Path(id): Path<i64>) -> AppResult<Json<Value>> {
    require_run(&st, id).await?;
    st.bench.stop(id);
    st.bench.wait(id).await;
    Ok(Json(progress(&st, id).await))
}

#[derive(Deserialize)]
struct KindQuery {
    kind: Option<String>,
}

async fn runs(State(st): State<Arc<AppState>>, Query(q): Query<KindQuery>) -> AppResult<Json<Vec<Value>>> {
    let kind = q.kind.unwrap_or_else(|| "bench".into());
    if kind != "bench" && kind != "live" {
        return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "kind must be 'bench' or 'live'"));
    }
    let k = kind.clone();
    let list = st
        .store
        .call(move |s| s.list_runs(&k))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut out = Vec::with_capacity(list.len());
    for r in list {
        let mut v = serde_json::to_value(&r).unwrap();
        if kind == "bench" {
            v["progress"] = progress(&st, r.id).await;
        }
        out.push(v);
    }
    Ok(Json(out))
}

async fn rows_of(st: &AppState, id: i64) -> AppResult<Vec<crate::metrics::ResultRow>> {
    st.store
        .call(move |s| s.rows(id))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn bench_metrics(State(st): State<Arc<AppState>>, Path(id): Path<i64>) -> AppResult<Json<Value>> {
    let run = require_run(&st, id).await?;
    let rows = rows_of(&st, id).await?;
    let levels = &st.levels;
    let cur = curves(&rows);
    let mut by: BTreeMap<(String, i64), Vec<&crate::metrics::ResultRow>> = BTreeMap::new();
    for r in &rows {
        by.entry((r.method.clone(), r.budget)).or_default().push(r);
    }
    let mut cost: BTreeMap<String, BTreeMap<i64, Value>> = BTreeMap::new();
    for ((method, budget), rs) in by {
        let tokens = py_round(mean(rs.iter().map(|r| r.tokens as f64)).unwrap_or(0.0));
        let seconds = round_to(mean(rs.iter().map(|r| r.seconds)).unwrap_or(0.0), 2);
        cost.entry(method).or_default().insert(budget, json!({"tokens": tokens, "seconds": seconds}));
    }
    let seed = run.config.get("seed").and_then(Value::as_i64).unwrap_or(0);
    Ok(Json(json!({
        "progress": progress(&st, id).await,
        "baseline": cur.get(BASELINE).and_then(|c| c.get(&1)),
        "by_level": level_table(&rows, levels),
        "compute_optimal": compute_optimal(&rows, levels, seed),
        "curves": cur,
        "cost": cost,
        "mock": run.config.get("mock").and_then(Value::as_bool).unwrap_or(false),
        "lock": run.lock,
        "config": run.config,
    })))
}

/// A float the way Python's csv module writes it (`1.0`, not `1`).
fn py_float(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 && x.abs() < 1e16 {
        format!("{x:.1}")
    } else {
        x.to_string()
    }
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

async fn export_csv(State(st): State<Arc<AppState>>, Path(id): Path<i64>) -> AppResult<Response> {
    require_run(&st, id).await?;
    let levels = &st.levels;
    let mut out = String::from("run_id,question_id,level,method,budget,accuracy,tokens,seconds\n");
    for r in rows_of(&st, id).await? {
        let level = levels.get(&r.question_id).map_or(String::new(), i64::to_string);
        out += &format!(
            "{id},{},{level},{},{},{},{},{}\n",
            csv_field(&r.question_id),
            csv_field(&r.method),
            r.budget,
            py_float(r.accuracy),
            r.tokens,
            py_float(r.seconds)
        );
    }
    let disposition = format!("attachment; filename=\"bench-{id}.csv\"");
    Ok((
        [(header::CONTENT_TYPE, "text/csv; charset=utf-8".to_string()), (header::CONTENT_DISPOSITION, disposition)],
        out,
    )
        .into_response())
}

async fn export_json(State(st): State<Arc<AppState>>, Path(id): Path<i64>) -> AppResult<Response> {
    let run = require_run(&st, id).await?;
    let levels = &st.levels;
    let rows: Vec<Value> = rows_of(&st, id)
        .await?
        .into_iter()
        .map(|r| {
            json!({"question_id": r.question_id, "level": levels.get(&r.question_id), "method": r.method,
                   "budget": r.budget, "accuracy": r.accuracy, "tokens": r.tokens, "seconds": r.seconds})
        })
        .collect();
    let body = json!({"run_id": id, "config": run.config, "lock": run.lock, "rows": rows});
    let disposition = format!("attachment; filename=\"bench-{id}.json\"");
    Ok(([(header::CONTENT_DISPOSITION, disposition)], Json(body)).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_origin_rules() {
        assert!(same_origin(None, Some("127.0.0.1:8000")));
        assert!(same_origin(Some("http://127.0.0.1:8000"), Some("127.0.0.1:8000")));
        assert!(!same_origin(Some("https://evil.example"), Some("127.0.0.1:8000")));
        assert!(!same_origin(Some("http://127.0.0.1:9999"), Some("127.0.0.1:8000")));
    }

    #[test]
    fn host_rules() {
        let none: Vec<String> = vec![];
        for ok in
            ["127.0.0.1:8000", "localhost:8000", "LOCALHOST", "app.localhost:8000", "192.168.1.20:8000", "[::1]:8000"]
        {
            assert!(host_allowed(Some(ok), &none), "{ok}");
        }
        for bad in
            ["evil.example:8000", "evil.example", "127.0.0.1.evil.example", "[evil]:8000", "localhost.evil.example"]
        {
            assert!(!host_allowed(Some(bad), &none), "{bad}");
        }
        assert!(host_allowed(Some("my-box.lan:8000"), &["my-box.lan".to_string()]));
        assert!(host_allowed(None, &none));
    }

    #[test]
    fn csv_floats_look_like_python() {
        assert_eq!(py_float(1.0), "1.0");
        assert_eq!(py_float(0.25), "0.25");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
    }

    #[test]
    fn every_ui_file_is_embedded() {
        let on_disk: Vec<String> = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/web"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        for f in on_disk {
            assert!(ASSETS.iter().any(|(n, _, _)| *n == f), "web/{f} is not embedded in the binary");
        }
    }
}
