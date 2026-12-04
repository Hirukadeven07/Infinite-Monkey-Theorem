//! Client for the Colab gateway (colab/gateway.py): one authenticated WebSocket that
//! multiplexes generation and PRM scoring. Every request is a job with its own queue.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, SplitSink, StreamExt};
use futures::SinkExt;
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::time::{timeout, Instant};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};
use tracing::{info, warn};

use crate::backend::{Backend, GenRequest, GenStream};
use crate::schema::{Done, Error, GenEvent, Result};

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;
type Sink = SplitSink<Ws, Message>;
type Incoming = std::result::Result<Value, Error>;

const PING_EVERY: Duration = Duration::from_secs(20);
const DEAD_AFTER: Duration = Duration::from_secs(60);
const LOST: &str = "connection to the Colab gateway was lost";

/// Normalize a pasted tunnel URL (`https://x.trycloudflare.com[/ws][/]`) to `wss://x/ws`.
/// Plain `ws://` is kept only for local hosts, so the token never crosses the internet unencrypted.
pub fn ws_url(pasted: &str) -> String {
    let mut s = pasted.trim().trim_end_matches('/');
    if let Some(stripped) = s.strip_suffix("/ws") {
        s = stripped.trim_end_matches('/');
    }
    let (scheme, rest) = match s.split_once("://") {
        Some((scheme, rest)) => (scheme.to_string(), rest),
        None => ("https".to_string(), s),
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = authority.rsplit_once(':').map_or(authority, |(h, _)| h);
    let host = host.trim_matches(|c| c == '[' || c == ']').to_lowercase();
    let local = matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1");
    let secure = scheme == "https" || scheme == "wss" || !local;
    format!("{}://{rest}/ws", if secure { "wss" } else { "ws" })
}

struct Inner {
    url: String,
    token: String,
    timeout: Duration,
    info: RwLock<Value>,
    sink: tokio::sync::Mutex<Option<Sink>>,
    /// Bumped on every new connection, so a stale reader can't clear a newer socket.
    generation: AtomicU64,
    connected: AtomicBool,
    closed: AtomicBool,
    connect_lock: tokio::sync::Mutex<()>,
    queues: Mutex<HashMap<String, UnboundedSender<Incoming>>>,
    reader: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

#[derive(Clone)]
pub struct ColabBackend {
    inner: Arc<Inner>,
}

impl ColabBackend {
    pub fn new(url: &str, token: &str) -> Self {
        Self::with_timeout(url, token, Duration::from_secs(20))
    }

    pub fn with_timeout(url: &str, token: &str, timeout: Duration) -> Self {
        ColabBackend {
            inner: Arc::new(Inner {
                url: ws_url(url),
                token: token.to_string(),
                timeout,
                info: RwLock::new(json!({})),
                sink: tokio::sync::Mutex::new(None),
                generation: AtomicU64::new(0),
                connected: AtomicBool::new(false),
                closed: AtomicBool::new(false),
                connect_lock: tokio::sync::Mutex::new(()),
                queues: Mutex::new(HashMap::new()),
                reader: Mutex::new(None),
            }),
        }
    }

    pub fn url(&self) -> &str {
        &self.inner.url
    }

    /// Open the socket and authenticate; returns the gateway's info.
    pub async fn connect(&self) -> Result<Value> {
        self.inner.connect().await
    }
}

impl Inner {
    async fn connect(self: &Arc<Self>) -> Result<Value> {
        let url = &self.url;
        let (mut ws, _) = match timeout(self.timeout, connect_async(url.as_str())).await {
            Ok(Ok(ok)) => ok,
            Ok(Err(e)) => return Err(Error::Backend(format!("could not connect to {url}: {e}"))),
            Err(_) => return Err(Error::Backend(format!("could not connect to {url}: timed out"))),
        };
        let auth = json!({"op": "auth", "token": self.token}).to_string();
        if let Err(e) = ws.send(Message::text(auth)).await {
            return Err(Error::Backend(format!("handshake failed: {e}")));
        }
        let reply = loop {
            match timeout(self.timeout, ws.next()).await {
                Err(_) => {
                    let _ = ws.close(None).await;
                    return Err(Error::Backend("handshake failed: timed out".into()));
                }
                Ok(None) => return Err(Error::Backend("connection closed (None)".into())),
                Ok(Some(Err(e))) => return Err(Error::Backend(format!("handshake failed: {e}"))),
                Ok(Some(Ok(Message::Close(frame)))) => {
                    let code = frame.map(|f| u16::from(f.code));
                    return Err(Error::Backend(if code == Some(4401) {
                        "bad token".into()
                    } else {
                        format!("connection closed ({})", code.map_or("None".into(), |c| c.to_string()))
                    }));
                }
                Ok(Some(Ok(Message::Text(t)))) => break t.to_string(),
                Ok(Some(Ok(_))) => continue,
            }
        };
        let msg: Value = serde_json::from_str(&reply).unwrap_or(Value::Null);
        if msg.get("type").and_then(Value::as_str) != Some("ready") {
            let _ = ws.close(None).await;
            return Err(Error::Backend(format!("unexpected handshake reply: {msg}")));
        }
        let info = msg.get("info").cloned().unwrap_or_else(|| json!({}));
        *self.info.write().unwrap() = info.clone();
        let (sink, read) = ws.split();
        let gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        *self.sink.lock().await = Some(sink);
        self.connected.store(true, Ordering::SeqCst);
        let me = Arc::clone(self);
        let handle = tokio::spawn(async move { me.read(read, gen).await });
        if let Some(old) = self.reader.lock().unwrap().replace(handle) {
            old.abort();
        }
        Ok(info)
    }

    async fn read(self: Arc<Self>, mut read: futures::stream::SplitStream<Ws>, gen: u64) {
        let mut last_seen = Instant::now();
        let mut ping = tokio::time::interval(PING_EVERY);
        ping.tick().await;
        let why = loop {
            tokio::select! {
                msg = read.next() => match msg {
                    Some(Ok(Message::Text(t))) => {
                        last_seen = Instant::now();
                        let Ok(msg) = serde_json::from_str::<Value>(&t) else { continue };
                        let job = match msg.get("job") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => continue,
                        };
                        if let Some(q) = self.queues.lock().unwrap().get(&job) {
                            let _ = q.send(Ok(msg));
                        }
                    }
                    Some(Ok(Message::Close(frame))) => break format!("the gateway closed it ({frame:?})"),
                    None => break "the socket ended".to_string(),
                    Some(Err(e)) => break e.to_string(),
                    Some(Ok(_)) => last_seen = Instant::now(), // ping / pong
                },
                _ = ping.tick() => {
                    if last_seen.elapsed() > DEAD_AFTER {
                        break format!("no reply for {} s", DEAD_AFTER.as_secs());
                    }
                    let mut sink = self.sink.lock().await;
                    if let Some(s) = sink.as_mut() {
                        if let Err(e) = s.send(Message::Ping(Vec::new().into())).await {
                            break format!("ping failed: {e}");
                        }
                    }
                }
            }
        };
        if self.generation.load(Ordering::SeqCst) == gen {
            if !self.closed.load(Ordering::SeqCst) {
                warn!("lost the connection to the Colab gateway: {why}");
            }
            self.connected.store(false, Ordering::SeqCst);
            *self.sink.lock().await = None;
        }
        for q in self.queues.lock().unwrap().values() {
            let _ = q.send(Err(Error::Backend(LOST.into())));
        }
    }

    /// Re-open a dropped socket with the saved URL and token (the tunnel can drop while Colab
    /// keeps serving, e.g. after the laptop sleeps). False if it can't, or if closed on purpose.
    async fn ensure_connected(self: &Arc<Self>) -> bool {
        if self.connected.load(Ordering::SeqCst) {
            return true;
        }
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        let _guard = self.connect_lock.lock().await;
        if !self.connected.load(Ordering::SeqCst) && !self.closed.load(Ordering::SeqCst) {
            match self.connect().await {
                Ok(_) => info!("reconnected to the Colab gateway"),
                Err(e) => warn!("could not reconnect to the Colab gateway: {e}"),
            }
        }
        self.connected.load(Ordering::SeqCst)
    }

    async fn send(self: &Arc<Self>, msg: Value) -> Result<()> {
        self.ensure_connected().await;
        let mut sink = self.sink.lock().await;
        let Some(s) = sink.as_mut() else {
            return Err(Error::Backend(
                "not connected to the Colab gateway (is the Colab notebook still running?)".into(),
            ));
        };
        s.send(Message::text(msg.to_string())).await.map_err(|e| Error::Backend(format!("send failed: {e}")))
    }

    fn open(&self) -> (String, UnboundedReceiver<Incoming>) {
        let job = uuid::Uuid::new_v4().simple().to_string();
        let (tx, rx) = unbounded_channel();
        self.queues.lock().unwrap().insert(job.clone(), tx);
        (job, rx)
    }
}

/// Removes a job's queue when its request goes away, and asks the gateway to cancel the job if
/// it hadn't finished (e.g. Stop was pressed, or a bench item failed elsewhere).
struct JobGuard {
    inner: Arc<Inner>,
    job: String,
    finished: bool,
}

impl JobGuard {
    fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        self.inner.queues.lock().unwrap().remove(&self.job);
        if !self.finished && self.inner.connected.load(Ordering::SeqCst) {
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                let (inner, job) = (Arc::clone(&self.inner), self.job.clone());
                rt.spawn(async move {
                    let _ = inner.send(json!({"op": "cancel", "job": job})).await;
                });
            }
        }
    }
}

fn check(msg: Incoming) -> Result<Value> {
    let msg = msg?;
    if msg.get("type").and_then(Value::as_str) == Some("error") {
        let m = msg.get("message").and_then(Value::as_str).unwrap_or("gateway error");
        return Err(Error::Job(m.to_string()));
    }
    Ok(msg)
}

fn to_event(msg: &Value) -> Option<Result<GenEvent>> {
    let index = msg.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
    let text = msg.get("text").and_then(Value::as_str).unwrap_or("").to_string();
    match msg.get("type").and_then(Value::as_str)? {
        "delta" => Some(Ok(GenEvent::Delta { index, text })),
        "done" => Some(Ok(GenEvent::Done(Done {
            index,
            text,
            tokens: msg.get("tokens").and_then(Value::as_i64).unwrap_or(0),
            finished: msg.get("finished").and_then(Value::as_bool).unwrap_or(true),
        }))),
        _ => None,
    }
}

#[async_trait]
impl Backend for ColabBackend {
    fn kind(&self) -> &'static str {
        "colab"
    }

    fn info(&self) -> Value {
        self.inner.info.read().unwrap().clone()
    }

    fn generate(&self, req: GenRequest) -> GenStream {
        let inner = Arc::clone(&self.inner);
        let (job, rx) = inner.open();
        let guard = JobGuard { inner: Arc::clone(&inner), job: job.clone(), finished: false };
        let request = json!({"op": "generate", "job": job, "prompt": req.prompt, "n": req.n, "stop": req.stop,
                             "deltas": req.deltas, "max_tokens": req.sampling.max_tokens,
                             "temperature": req.sampling.temperature, "top_p": req.sampling.top_p,
                             "top_k": req.sampling.top_k});
        // State: (guard, queue, request still to send, stopped).
        stream::unfold((guard, rx, Some(request), false), move |(mut guard, mut rx, request, stopped)| {
            let inner = Arc::clone(&inner);
            async move {
                if stopped {
                    return None;
                }
                if let Some(r) = request {
                    if let Err(e) = inner.send(r).await {
                        guard.finish();
                        return Some((Err(e), (guard, rx, None, true)));
                    }
                }
                loop {
                    let msg = match rx.recv().await {
                        Some(m) => check(m),
                        None => Err(Error::Backend(LOST.into())),
                    };
                    match msg {
                        Err(e) => {
                            if matches!(e, Error::Job(_)) {
                                guard.finish();
                            }
                            return Some((Err(e), (guard, rx, None, true)));
                        }
                        Ok(m) if m.get("type").and_then(Value::as_str) == Some("end") => {
                            guard.finish();
                            return None;
                        }
                        Ok(m) => {
                            if let Some(ev) = to_event(&m) {
                                return Some((ev, (guard, rx, None, false)));
                            }
                        }
                    }
                }
            }
        })
        .boxed()
    }

    async fn score(&self, problem: &str, solutions: Vec<Vec<String>>) -> Result<Vec<Vec<f64>>> {
        let (job, mut rx) = self.inner.open();
        let mut guard = JobGuard { inner: Arc::clone(&self.inner), job: job.clone(), finished: false };
        self.inner.send(json!({"op": "score", "job": job, "problem": problem, "solutions": solutions})).await?;
        let msg = rx.recv().await.unwrap_or_else(|| Err(Error::Backend(LOST.into())));
        guard.finish();
        let msg = check(msg)?;
        serde_json::from_value(msg.get("scores").cloned().unwrap_or(Value::Null))
            .map_err(|e| Error::Job(format!("bad scores from gateway: {e}")))
    }

    fn connected(&self) -> bool {
        self.inner.connected.load(Ordering::SeqCst)
    }

    async fn ensure_connected(&self) -> bool {
        self.inner.ensure_connected().await
    }

    async fn close(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        self.inner.connected.store(false, Ordering::SeqCst);
        if let Some(mut s) = self.inner.sink.lock().await.take() {
            let _ = s.send(Message::Close(None)).await;
            let _ = s.close().await;
        }
        if let Some(r) = self.inner.reader.lock().unwrap().take() {
            r.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_url_normalizes_pasted_urls() {
        assert_eq!(ws_url("https://abc.trycloudflare.com"), "wss://abc.trycloudflare.com/ws");
        assert_eq!(ws_url("https://abc.trycloudflare.com/ws/"), "wss://abc.trycloudflare.com/ws");
        assert_eq!(ws_url("abc.trycloudflare.com"), "wss://abc.trycloudflare.com/ws");
        assert_eq!(ws_url("http://abc.trycloudflare.com"), "wss://abc.trycloudflare.com/ws");
        assert_eq!(ws_url("ws://abc.trycloudflare.com/ws"), "wss://abc.trycloudflare.com/ws");
        assert_eq!(ws_url("http://127.0.0.1:8001"), "ws://127.0.0.1:8001/ws");
        assert_eq!(ws_url("http://localhost:8001/ws"), "ws://localhost:8001/ws");
        assert_eq!(ws_url("http://[::1]:8001"), "ws://[::1]:8001/ws");
        assert_eq!(ws_url("  https://abc.trycloudflare.com/  "), "wss://abc.trycloudflare.com/ws");
    }
}
