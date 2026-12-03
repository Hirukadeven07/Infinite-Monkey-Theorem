//! The web app end to end: a real server on a free port, the fake model, a temporary database.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use infinite_monkey::backend::{Backend, GenRequest, GenStream};
use infinite_monkey::schema::Result as MResult;
use infinite_monkey::server::{router, AppState, Config};
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/math500_sample.jsonl");
const QID: &str = "test/precalculus/1303.json";

struct App {
    base: String,
    state: Arc<AppState>,
    http: reqwest::Client,
    _dir: TempDir,
}

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn app() -> App {
    let dir = std::env::temp_dir().join(format!("monkey-server-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = Config { data: FIXTURE.into(), db: dir.join("t.db"), mock_delay: 0.0, allowed_hosts: vec![] };
    let state = AppState::new(cfg).await.unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let r = router(state.clone());
    tokio::spawn(async move { axum::serve(listener, r).await.unwrap() });
    App { base: format!("http://{addr}"), state, http: reqwest::Client::new(), _dir: TempDir(dir) }
}

impl App {
    async fn get(&self, path: &str) -> (u16, Value) {
        let r = self.http.get(format!("{}{path}", self.base)).send().await.unwrap();
        (r.status().as_u16(), serde_json::from_str(&r.text().await.unwrap()).unwrap_or(Value::Null))
    }

    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let r = self
            .http
            .post(format!("{}{path}", self.base))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap();
        (r.status().as_u16(), serde_json::from_str(&r.text().await.unwrap()).unwrap_or(Value::Null))
    }

    async fn ws(&self) -> tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>> {
        let url = format!("{}/ws/live", self.base.replace("http", "ws"));
        tokio_tungstenite::connect_async(url).await.unwrap().0
    }
}

type Ws = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::text(v.to_string())).await.unwrap();
}

async fn recv(ws: &mut Ws) -> Value {
    loop {
        let m = tokio::time::timeout(Duration::from_secs(10), ws.next()).await.unwrap().unwrap().unwrap();
        if let Message::Text(t) = m {
            return serde_json::from_str(&t).unwrap();
        }
    }
}

/// Event types until `stop` (or an error), and the last event.
async fn collect_until(ws: &mut Ws, stop: &str) -> (Vec<String>, Value) {
    let mut types = vec![];
    loop {
        let msg = recv(ws).await;
        let t = msg["type"].as_str().unwrap().to_string();
        types.push(t.clone());
        if t == stop || t == "error" {
            return (types, msg);
        }
    }
}

#[tokio::test]
async fn backend_default_is_mock() {
    let a = app().await;
    let (_, r) = a.get("/api/backend").await;
    assert_eq!(
        (r["kind"].as_str(), r["connected"].as_bool(), r["info"]["mock"].as_bool()),
        (Some("mock"), Some(true), Some(true))
    );
}

#[tokio::test]
async fn questions_filter() {
    let a = app().await;
    let (_, qs) = a.get("/api/questions").await;
    let qs = qs.as_array().unwrap();
    assert_eq!(qs.len(), 10);
    for k in ["id", "level", "subject", "problem", "answer"] {
        assert!(qs[0].get(k).is_some());
    }
    let (_, l2) = a.get("/api/questions?level=2").await;
    assert!(l2.as_array().unwrap().iter().all(|q| q["level"] == 2));
}

#[tokio::test]
async fn live_bon_runs_and_is_saved() {
    let a = app().await;
    let mut ws = a.ws().await;
    send(&mut ws, json!({"op": "run", "question_id": QID, "method": "bon", "budget": 4})).await;
    let (types, last) = collect_until(&mut ws, "run_end").await;
    assert_eq!(last["type"], "run_end");
    for t in ["sample_delta", "tally", "baseline"] {
        assert!(types.iter().any(|x| x == t), "{t}");
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (_, runs) = a.get("/api/runs?kind=live").await;
    assert_eq!(runs.as_array().unwrap().len(), 1);
    assert_eq!(runs[0]["config"]["method"], "bon");
}

#[tokio::test]
async fn live_custom_question() {
    let a = app().await;
    let mut ws = a.ws().await;
    let custom = json!({"problem": "What is 6*7?", "answer": "42"});
    send(&mut ws, json!({"op": "run", "custom": custom, "method": "majority", "budget": 4})).await;
    let (_, last) = collect_until(&mut ws, "run_end").await;
    assert_eq!(last["type"], "run_end");
}

#[tokio::test]
async fn live_bad_requests_send_error() {
    let a = app().await;
    for msg in [
        json!({"op": "run", "question_id": QID, "method": "beam", "budget": 6}),
        json!({"op": "run", "question_id": "nope", "method": "bon", "budget": 4}),
        json!({"op": "run", "question_id": QID, "method": "magic", "budget": 4}),
        json!({"op": "run", "custom": {"problem": "", "answer": "1"}, "method": "bon", "budget": 4}),
    ] {
        let mut ws = a.ws().await;
        send(&mut ws, msg.clone()).await;
        let (_, last) = collect_until(&mut ws, "run_end").await;
        assert_eq!(last["type"], "error", "{msg}");
        assert!(!last["message"].as_str().unwrap().is_empty());
    }
}

#[tokio::test]
async fn live_stop() {
    let a = app().await;
    a.state
        .set_backend(Arc::new(infinite_monkey::mock::MockBackend::new(a.state.questions.clone()).with_delay(0.01)))
        .await;
    let mut ws = a.ws().await;
    send(&mut ws, json!({"op": "run", "question_id": QID, "method": "revisions", "budget": 8})).await;
    assert_eq!(recv(&mut ws).await["type"], "run_start");
    send(&mut ws, json!({"op": "stop"})).await;
    let (types, last) = collect_until(&mut ws, "stopped").await;
    assert_eq!(last["type"], "stopped");
    assert!(!types.iter().any(|t| t == "run_end"));
}

#[tokio::test]
async fn live_socket_refuses_other_sites() {
    let a = app().await;
    let mut req = format!("{}/ws/live", a.base.replace("http", "ws")).into_client_request().unwrap();
    req.headers_mut().insert("origin", "https://evil.example".parse().unwrap());
    assert!(tokio_tungstenite::connect_async(req).await.is_err());
}

#[tokio::test]
async fn cross_site_writes_are_refused() {
    let a = app().await;
    let r = a
        .http
        .post(format!("{}/api/bench/1/stop", a.base))
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);
}

#[tokio::test]
async fn backend_bad_url_502() {
    let a = app().await;
    let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().port();
    let (code, r) =
        a.post("/api/backend", json!({"kind": "colab", "url": format!("http://127.0.0.1:{port}"), "token": "x"})).await;
    assert_eq!(code, 502);
    assert!(!r["detail"].as_str().unwrap().is_empty());
    assert_eq!(a.get("/api/backend").await.1["kind"], "mock");
    assert_eq!(a.post("/api/backend", json!({"kind": "colab"})).await.0, 422);
    assert_eq!(a.post("/api/backend", json!({"kind": "gpu"})).await.0, 422);
}

#[tokio::test]
async fn bench_metrics_and_export() {
    let a = app().await;
    let cfg = json!({"per_level": 1, "pool_size": 4, "beam_budgets": [4], "revision_budgets": [2], "repeats": 10});
    let (code, r) = a.post("/api/bench", cfg).await;
    assert_eq!(code, 200, "{r}");
    let rid = r["run_id"].as_i64().unwrap();
    let mut m = Value::Null;
    for _ in 0..300 {
        m = a.get(&format!("/api/bench/{rid}/metrics")).await.1;
        if m["progress"]["status"] != "running" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(m["progress"]["status"], "done");
    assert_eq!(m["progress"]["done"], 15);
    assert_eq!(m["mock"], true);
    assert!(!m["baseline"].is_null());
    for k in ["majority", "bon", "beam", "revisions", "pass@1"] {
        assert!(m["curves"].get(k).is_some(), "{k}");
    }
    assert!(!m["compute_optimal"].as_object().unwrap().is_empty());
    assert!(!m["by_level"].as_array().unwrap().is_empty());
    assert!(m["cost"]["bon"].is_object());

    let csv = a.http.get(format!("{}/api/bench/{rid}/export.csv", a.base)).send().await.unwrap().text().await.unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines[0], "run_id,question_id,level,method,budget,accuracy,tokens,seconds");
    assert!(lines.len() > 15);
    let (_, js) = a.get(&format!("/api/bench/{rid}/export.json")).await;
    assert_eq!(js["config"]["pool_size"], 4);
    assert!(!js["rows"].as_array().unwrap().is_empty());

    let (_, runs) = a.get("/api/runs").await;
    assert_eq!(runs[0]["progress"]["status"], "done");

    let (code, bad) = a.post("/api/bench", json!({"beam_budgets": [6]})).await;
    assert_eq!(code, 422);
    assert!(bad["detail"][0]["msg"].as_str().unwrap().contains("multiples of 4"));
    assert_eq!(a.post("/api/bench/999/resume", json!({})).await.0, 404);
}

#[tokio::test]
async fn ui_assets_are_served_and_revalidated() {
    let a = app().await;
    for path in ["/", "/static/app.js", "/static/styles.css"] {
        let r = a.http.get(format!("{}{path}", a.base)).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200, "{path}");
        assert_eq!(r.headers()["cache-control"], "no-cache");
    }
    let r = a.http.get(format!("{}/static/app.js", a.base)).send().await.unwrap();
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/javascript"));
    assert_eq!(a.http.get(format!("{}/static/nope.js", a.base)).send().await.unwrap().status().as_u16(), 404);
}

/// A Colab backend whose socket dropped but whose gateway is still up.
struct Dropped {
    connected: std::sync::atomic::AtomicBool,
    hang: bool,
}

#[async_trait]
impl Backend for Dropped {
    fn kind(&self) -> &'static str {
        "colab"
    }
    fn info(&self) -> Value {
        json!({"mock": false})
    }
    fn generate(&self, _: GenRequest) -> GenStream {
        futures::stream::empty().boxed()
    }
    async fn score(&self, _: &str, _: Vec<Vec<String>>) -> MResult<Vec<Vec<f64>>> {
        Ok(vec![])
    }
    fn connected(&self) -> bool {
        self.connected.load(std::sync::atomic::Ordering::SeqCst)
    }
    async fn ensure_connected(&self) -> bool {
        if self.hang {
            tokio::time::sleep(Duration::from_secs(30)).await;
            return false;
        }
        self.connected.store(true, std::sync::atomic::Ordering::SeqCst);
        true
    }
}

#[tokio::test]
async fn backend_status_reconnects_a_dropped_socket() {
    let a = app().await;
    a.state.set_backend(Arc::new(Dropped { connected: false.into(), hang: false })).await;
    assert_eq!(a.get("/api/backend").await.1["connected"], true);
}

#[tokio::test]
async fn backend_status_does_not_hang_on_a_dead_tunnel() {
    let a = app().await;
    a.state.set_backend(Arc::new(Dropped { connected: false.into(), hang: true })).await;
    let t = Instant::now();
    assert_eq!(a.get("/api/backend").await.1["connected"], false);
    assert!(t.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn bench_start_reconnects_instead_of_409() {
    let a = app().await;
    a.state.set_backend(Arc::new(Dropped { connected: false.into(), hang: false })).await;
    let (code, _) = a.post("/api/bench", json!({"per_level": 1, "methods": ["pool"], "pool_size": 1})).await;
    assert_eq!(code, 200);
}

#[tokio::test]
async fn rebound_domain_names_are_refused() {
    let a = app().await;
    let port = a.base.rsplit(':').next().unwrap().to_string();
    let get = |host: String| a.http.get(format!("{}/api/runs", a.base)).header("host", host).send();
    assert_eq!(get(format!("evil.example:{port}")).await.unwrap().status().as_u16(), 403);
    assert_eq!(get(format!("localhost:{port}")).await.unwrap().status().as_u16(), 200);
    // Same-origin by the browser's rules, but under a rebound name: still refused.
    let r = a
        .http
        .post(format!("{}/api/bench", a.base))
        .header("host", format!("evil.example:{port}"))
        .header("origin", format!("http://evil.example:{port}"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 403);
}
