//! The Colab client against an in-process fake of colab/gateway.py (same protocol, fake model).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{SinkExt, StreamExt};
use infinite_monkey::backend::{Backend, GenRequest};
use infinite_monkey::colab::ColabBackend;
use infinite_monkey::schema::{Error, GenEvent, Sampling};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::Message;

const TOKEN: &str = "t0k";

#[derive(Default)]
struct Stats {
    cancelled: AtomicBool,
    connections: AtomicUsize,
    prompts: Mutex<Vec<String>>,
}

struct Gateway {
    port: u16,
    stats: Arc<Stats>,
    /// Sending `true` drops every open connection (the tunnel dying); the server keeps listening.
    kill: watch::Sender<bool>,
}

impl Gateway {
    async fn start(slow: bool) -> Gateway {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let stats = Arc::new(Stats::default());
        let (kill, kill_rx) = watch::channel(false);
        let st = stats.clone();
        tokio::spawn(async move {
            while let Ok((tcp, _)) = listener.accept().await {
                let st = st.clone();
                let mut kill_rx = kill_rx.clone();
                kill_rx.mark_unchanged(); // only kills from now on
                tokio::spawn(async move {
                    if let Ok(ws) = tokio_tungstenite::accept_async(tcp).await {
                        serve(ws, slow, st, kill_rx).await;
                    }
                });
            }
        });
        Gateway { port, stats, kill }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn drop_connections(&self) {
        let _ = self.kill.send(true);
        let _ = self.kill.send(false);
    }
}

async fn serve(
    ws: tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    slow: bool,
    stats: Arc<Stats>,
    mut kill: watch::Receiver<bool>,
) {
    let (mut sink, mut read) = ws.split();
    let first = read.next().await;
    let authed = matches!(&first, Some(Ok(Message::Text(t)))
        if serde_json::from_str::<Value>(t).ok().is_some_and(|m| m["op"] == "auth" && m["token"] == TOKEN));
    if !authed {
        let frame = CloseFrame { code: CloseCode::Library(4401), reason: "".into() };
        let _ = sink.send(Message::Close(Some(frame))).await;
        return;
    }
    stats.connections.fetch_add(1, Ordering::SeqCst);
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        while let Some(v) = out_rx.recv().await {
            if sink.send(Message::text(v.to_string())).await.is_err() {
                break;
            }
        }
    });
    let info = json!({"policy_model": "fake", "prm_model": "fake-prm", "prm_precision": "bf16", "gpu": "FakeGPU",
                      "vllm_version": "0.0", "policy_dtype": "bfloat16", "mock": false});
    out_tx.send(json!({"type": "ready", "info": info})).unwrap();
    let mut jobs: HashMap<String, tokio::task::JoinHandle<()>> = HashMap::new();
    loop {
        let msg = tokio::select! {
            m = read.next() => m,
            _ = kill.changed() => break,
        };
        let Some(Ok(Message::Text(t))) = msg else { break };
        let m: Value = serde_json::from_str(&t).unwrap();
        let job = m["job"].as_str().unwrap_or("").to_string();
        match m["op"].as_str() {
            Some("generate") => {
                let (out, st, j) = (out_tx.clone(), stats.clone(), job.clone());
                st.prompts.lock().unwrap().push(m["prompt"].as_str().unwrap().to_string());
                jobs.insert(job, tokio::spawn(async move { fake_generate(out, st, j, m, slow).await }));
            }
            Some("score") => {
                let scores: Vec<Vec<f64>> =
                    m["solutions"].as_array().unwrap().iter().map(|s| vec![0.5; s.as_array().unwrap().len()]).collect();
                out_tx.send(json!({"job": job, "type": "scores", "scores": scores})).unwrap();
            }
            Some("cancel") => {
                if let Some(h) = jobs.remove(&job) {
                    if !h.is_finished() {
                        h.abort();
                        stats.cancelled.store(true, Ordering::SeqCst);
                    }
                }
                out_tx.send(json!({"job": job, "type": "end"})).unwrap();
            }
            _ => {}
        }
    }
    for h in jobs.values() {
        h.abort();
    }
    writer.abort();
}

async fn fake_generate(out: mpsc::UnboundedSender<Value>, _st: Arc<Stats>, job: String, m: Value, slow: bool) {
    if m["prompt"] == "FAIL" {
        let _ = out.send(json!({"job": job, "type": "error", "message": "RuntimeError: boom"}));
        return;
    }
    let n = m["n"].as_u64().unwrap() as usize;
    let deltas = m["deltas"] != false;
    let chunks = if slow { 200 } else { 2 };
    let mut texts = vec![String::new(); n];
    for c in 0..chunks {
        for (i, t) in texts.iter_mut().enumerate() {
            let piece = format!("w{c} ");
            t.push_str(&piece);
            if deltas {
                let _ = out.send(json!({"job": job, "type": "delta", "index": i, "text": piece}));
            }
        }
        if slow {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    for (i, t) in texts.iter().enumerate() {
        let _ = out.send(json!({"job": job, "type": "done", "index": i, "text": t, "tokens": chunks,
                                "finished": m["stop"].is_null()}));
    }
    let _ = out.send(json!({"job": job, "type": "end"}));
}

fn req(prompt: &str, n: usize, deltas: bool) -> GenRequest {
    GenRequest { prompt: prompt.into(), n, sampling: Sampling::default(), stop: None, deltas }
}

async fn collect(be: &ColabBackend, r: GenRequest) -> Result<Vec<GenEvent>, Error> {
    let mut s = be.generate(r);
    let mut out = vec![];
    while let Some(ev) = s.next().await {
        out.push(ev?);
    }
    Ok(out)
}

#[tokio::test]
async fn generate_and_score_against_gateway() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    let info = be.connect().await.unwrap();
    assert_eq!(info["gpu"], "FakeGPU");
    assert_eq!(be.info()["gpu"], "FakeGPU");
    let ev = collect(&be, req("p", 2, true)).await.unwrap();
    let dones: Vec<_> = ev.iter().filter_map(|e| if let GenEvent::Done(d) = e { Some(d) } else { None }).collect();
    assert_eq!(dones.len(), 2);
    assert_eq!(dones[0].text, "w0 w1 ");
    assert!(ev.iter().any(|e| matches!(e, GenEvent::Delta { .. })));
    let s = be.score("p", vec![vec!["a".into(), "b".into()], vec!["c".into()]]).await.unwrap();
    assert_eq!(s, vec![vec![0.5, 0.5], vec![0.5]]);
    be.close().await;
}

#[tokio::test]
async fn job_error_is_a_job_error() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    assert!(matches!(collect(&be, req("FAIL", 1, true)).await, Err(Error::Job(m)) if m.contains("boom")));
    // The socket is still fine afterwards.
    assert_eq!(collect(&be, req("p", 1, true)).await.unwrap().len(), 3);
}

#[tokio::test]
async fn without_deltas_only_dones_arrive() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    let ev = collect(&be, req("p", 3, false)).await.unwrap();
    assert_eq!(ev.len(), 3);
    assert!(ev.iter().all(|e| matches!(e, GenEvent::Done(_))));
}

#[tokio::test]
async fn bad_token() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), "wrong");
    assert_eq!(be.connect().await, Err(Error::Backend("bad token".into())));
}

#[tokio::test]
async fn unreachable_url() {
    let port = TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().port();
    let be = ColabBackend::new(&format!("http://127.0.0.1:{port}"), TOKEN);
    assert!(matches!(be.connect().await, Err(Error::Backend(m)) if m.starts_with("could not connect")));
}

#[tokio::test]
async fn disconnect_mid_stream_raises_backend_error() {
    let gw = Gateway::start(true).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    let mut s = be.generate(req("p", 1, true));
    s.next().await.unwrap().unwrap();
    gw.drop_connections();
    let mut err = None;
    while let Some(ev) = s.next().await {
        if let Err(e) = ev {
            err = Some(e);
            break;
        }
    }
    assert!(matches!(err, Some(Error::Backend(m)) if m.contains("lost")));
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_job() {
    let gw = Gateway::start(true).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    {
        let mut s = be.generate(req("p", 1, true));
        s.next().await.unwrap().unwrap();
    } // dropped early
    for _ in 0..100 {
        if gw.stats.cancelled.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(gw.stats.cancelled.load(Ordering::SeqCst));
}

#[tokio::test]
async fn reconnects_after_socket_drop() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    gw.drop_connections();
    for _ in 0..100 {
        if !be.connected() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!be.connected());
    // The next request re-opens the socket with the saved URL and token.
    assert_eq!(collect(&be, req("p", 1, true)).await.unwrap().len(), 3);
    assert!(be.connected());
    assert_eq!(gw.stats.connections.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn closed_backend_never_reconnects() {
    let gw = Gateway::start(false).await;
    let be = ColabBackend::new(&gw.url(), TOKEN);
    be.connect().await.unwrap();
    be.close().await;
    assert!(!be.ensure_connected().await);
    assert!(matches!(collect(&be, req("p", 1, true)).await, Err(Error::Backend(m)) if m.contains("not connected")));
}

/// Against a real colab/gateway.py serving the fake policy (CI runs this). Locally:
/// `python -m tools.fake_gateway --token t0k`, then
/// `MONKEY_GATEWAY_URL=http://127.0.0.1:8765 MONKEY_GATEWAY_TOKEN=t0k cargo test -- --ignored`
#[tokio::test]
#[ignore]
async fn against_the_python_gateway() {
    let url = std::env::var("MONKEY_GATEWAY_URL").expect("MONKEY_GATEWAY_URL");
    let token = std::env::var("MONKEY_GATEWAY_TOKEN").expect("MONKEY_GATEWAY_TOKEN");
    let be = ColabBackend::new(&url, &token);
    assert!(be.connect().await.unwrap().get("gpu").is_some());
    let ev = collect(&be, req("p", 2, true)).await.unwrap();
    assert_eq!(ev.iter().filter(|e| matches!(e, GenEvent::Done(_))).count(), 2);
    let quiet = collect(&be, req("p", 2, false)).await.unwrap();
    assert!(quiet.iter().all(|e| matches!(e, GenEvent::Done(_))));
    assert!(matches!(collect(&be, req("FAIL", 1, true)).await, Err(Error::Job(_))));
    assert_eq!(be.score("p", vec![vec!["a".into()]]).await.unwrap(), vec![vec![0.5]]);
    let bad = ColabBackend::new(&url, "wrong");
    assert_eq!(bad.connect().await, Err(Error::Backend("bad token".into())));
    be.close().await;
}
