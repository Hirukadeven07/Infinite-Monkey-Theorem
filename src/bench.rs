//! Benchmark runs: resumable, config-locked control tests over a stratified MATH-500 subset.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Semaphore;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use crate::backend::Backend;
use crate::data::stratified_subset;
use crate::methods::beam::{run_beam, BeamOptions, BEAM_WIDTH};
use crate::methods::{run_revisions, run_sampling, RunContext, Vote};
use crate::metrics::{mean, pool_rows, py_round, ResultRow};
use crate::prompts::PROMPT_VERSION;
use crate::schema::{Error, Question, Result, Sampling};
use crate::store::Store;

/// Backend facts a run is locked to: resuming on a different model or precision is refused.
pub const LOCK_KEYS: [&str; 5] = ["policy_model", "policy_dtype", "prm_model", "prm_precision", "vllm_version"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Item {
    Pool,
    Beam,
    Revisions,
}

impl Item {
    pub fn name(self) -> &'static str {
        match self {
            Item::Pool => "pool",
            Item::Beam => "beam",
            Item::Revisions => "revisions",
        }
    }
}

fn d_per_level() -> i64 {
    10
}
fn d_pool() -> i64 {
    64
}
fn d_beam() -> Vec<i64> {
    vec![4, 16]
}
fn d_rev() -> Vec<i64> {
    vec![4, 8]
}
fn d_methods() -> Vec<Item> {
    vec![Item::Pool, Item::Beam, Item::Revisions]
}
fn d_concurrency() -> i64 {
    4
}
fn d_repeats() -> i64 {
    100
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchConfig {
    #[serde(default = "d_per_level")]
    pub per_level: i64,
    #[serde(default)]
    pub seed: i64,
    #[serde(default = "d_pool")]
    pub pool_size: i64,
    #[serde(default = "d_beam")]
    pub beam_budgets: Vec<i64>,
    #[serde(default = "d_rev")]
    pub revision_budgets: Vec<i64>,
    #[serde(default = "d_methods")]
    pub methods: Vec<Item>,
    /// A reference run: only the sampling pool, for comparing other runs against.
    #[serde(default)]
    pub reference: bool,
    #[serde(default = "d_concurrency")]
    pub concurrency: i64,
    #[serde(default = "d_repeats")]
    pub repeats: i64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        serde_json::from_value(json!({})).unwrap()
    }
}

impl BenchConfig {
    /// Problems with the config, as (field, message) pairs.
    pub fn validate(&self) -> Vec<(&'static str, String)> {
        let mut errs = vec![];
        let w = BEAM_WIDTH as i64;
        let bad: Vec<i64> = self.beam_budgets.iter().copied().filter(|b| *b < w || b % w != 0).collect();
        if !bad.is_empty() {
            errs.push(("beam_budgets", format!("beam budgets must be multiples of {w}: {bad:?}")));
        }
        if self.revision_budgets.iter().any(|b| *b < 1) {
            errs.push(("revision_budgets", "must be at least 1".into()));
        }
        for (name, v) in [
            ("per_level", self.per_level),
            ("pool_size", self.pool_size),
            ("concurrency", self.concurrency),
            ("repeats", self.repeats),
        ] {
            if v < 1 {
                errs.push((name, "must be at least 1".into()));
            }
        }
        errs
    }

    /// Read back a config stored with a run (it carries extra keys such as `mock`).
    pub fn from_stored(config: &Value) -> Self {
        serde_json::from_value(config.clone()).unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ResumeError {
    #[error("no such bench run")]
    NotFound,
    #[error("backend config differs from this run's: {}", .0.join(", "))]
    ConfigMismatch(Vec<String>),
}

pub fn lock_for(info: &Value, sampling: &Sampling) -> Value {
    let mut lock = serde_json::Map::new();
    for k in LOCK_KEYS {
        lock.insert(k.into(), info.get(k).cloned().unwrap_or(Value::Null));
    }
    lock.insert("sampling".into(), json!(sampling));
    lock.insert("prompt_version".into(), json!(PROMPT_VERSION));
    Value::Object(lock)
}

/// 1, 2, 4, ... up to the pool size, plus the pool size itself.
pub fn pool_budgets(pool_size: i64) -> Vec<i64> {
    let mut out = vec![];
    let mut k = 1;
    while k <= pool_size {
        out.push(k);
        k *= 2;
    }
    if out.last() != Some(&pool_size) {
        out.push(pool_size);
    }
    out
}

pub fn bench_items(cfg: &BenchConfig, questions: &[Question]) -> Vec<(Question, Item, i64)> {
    let mut items = vec![];
    for q in stratified_subset(questions, cfg.per_level.max(0) as usize, cfg.seed) {
        if cfg.reference || cfg.methods.contains(&Item::Pool) {
            items.push((q.clone(), Item::Pool, cfg.pool_size));
        }
        if cfg.reference {
            continue;
        }
        if cfg.methods.contains(&Item::Beam) {
            items.extend(cfg.beam_budgets.iter().map(|b| (q.clone(), Item::Beam, *b)));
        }
        if cfg.methods.contains(&Item::Revisions) {
            items.extend(cfg.revision_budgets.iter().map(|b| (q.clone(), Item::Revisions, *b)));
        }
    }
    items
}

struct Task {
    cancel: CancellationToken,
    handle: JoinHandle<()>,
}

pub struct BenchRunner {
    store: Arc<Store>,
    questions: Arc<Vec<Question>>,
    sampling: Sampling,
    tasks: Mutex<HashMap<i64, Task>>,
    durations: Mutex<HashMap<i64, Vec<f64>>>,
    errors: Mutex<HashMap<i64, String>>,
}

fn db(e: rusqlite::Error) -> Error {
    Error::Internal(format!("database: {e}"))
}

impl BenchRunner {
    pub fn new(store: Arc<Store>, questions: Arc<Vec<Question>>, sampling: Sampling) -> Arc<Self> {
        Arc::new(BenchRunner {
            store,
            questions,
            sampling,
            tasks: Mutex::default(),
            durations: Mutex::default(),
            errors: Mutex::default(),
        })
    }

    pub async fn start(self: &Arc<Self>, cfg: BenchConfig, backend: Arc<dyn Backend>) -> Result<i64> {
        let info = backend.info();
        let mut config = serde_json::to_value(&cfg).unwrap();
        config["mock"] = json!(backend.is_mock());
        config["gpu"] = info.get("gpu").cloned().unwrap_or(Value::Null);
        let lock = lock_for(&info, &self.sampling);
        let run_id = self.store.call(move |s| s.create_run("bench", &config, &lock)).await.map_err(db)?;
        info!(
            run = run_id,
            items = bench_items(&cfg, &self.questions).len(),
            concurrency = cfg.concurrency,
            backend = backend.kind(),
            "bench started"
        );
        self.launch(run_id, cfg, backend).await?;
        Ok(run_id)
    }

    pub async fn resume(
        self: &Arc<Self>,
        run_id: i64,
        backend: Arc<dyn Backend>,
    ) -> std::result::Result<(), ResumeError> {
        let run = self.store.call(move |s| s.get_run(run_id)).await.ok().flatten().ok_or(ResumeError::NotFound)?;
        if self.is_running(run_id) {
            return Ok(());
        }
        let current = lock_for(&backend.info(), &self.sampling);
        let diff: Vec<String> = run
            .lock
            .as_object()
            .map(|m| m.iter().filter(|(k, v)| current.get(k.as_str()) != Some(v)).map(|(k, _)| k.clone()).collect())
            .unwrap_or_default();
        if !diff.is_empty() {
            return Err(ResumeError::ConfigMismatch(diff));
        }
        info!(run = run_id, "bench resumed");
        let _ = self.launch(run_id, BenchConfig::from_stored(&run.config), backend).await;
        Ok(())
    }

    fn is_running(&self, run_id: i64) -> bool {
        self.tasks.lock().unwrap().get(&run_id).is_some_and(|t| !t.handle.is_finished())
    }

    /// Ask a run to stop; `wait` returns once it has.
    pub fn stop(&self, run_id: i64) {
        if let Some(t) = self.tasks.lock().unwrap().get(&run_id) {
            t.cancel.cancel();
        }
    }

    pub async fn wait(&self, run_id: i64) {
        let handle = self.tasks.lock().unwrap().remove(&run_id).map(|t| t.handle);
        if let Some(h) = handle {
            let _ = h.await;
        }
    }

    /// The run's status, item counts and ETA, read on the blocking pool (see [`Store::call`]).
    pub async fn progress(self: &Arc<Self>, run_id: i64) -> Option<Value> {
        let me = Arc::clone(self);
        tokio::task::spawn_blocking(move || me.progress_now(run_id)).await.ok().flatten()
    }

    fn progress_now(&self, run_id: i64) -> Option<Value> {
        let run = self.store.get_run(run_id).ok().flatten()?;
        let cfg = BenchConfig::from_stored(&run.config);
        let total = bench_items(&cfg, &self.questions).len();
        let done = self.store.done_items(run_id).map(|d| d.len()).unwrap_or(0);
        let eta = self
            .durations
            .lock()
            .unwrap()
            .get(&run_id)
            .and_then(|d| mean(d.iter().copied()))
            .filter(|_| run.status == "running");
        let eta = eta.map(|m| py_round(m * total.saturating_sub(done) as f64 / cfg.concurrency.max(1) as f64));
        Some(json!({"status": run.status, "done": done, "total": total,
                    "failed": self.store.failed_count(run_id).unwrap_or(0), "eta_seconds": eta,
                    "error": self.errors.lock().unwrap().get(&run_id)}))
    }

    async fn launch(self: &Arc<Self>, run_id: i64, cfg: BenchConfig, backend: Arc<dyn Backend>) -> Result<()> {
        self.errors.lock().unwrap().remove(&run_id);
        self.store.call(move |s| s.set_status(run_id, "running")).await.map_err(db)?;
        let cancel = CancellationToken::new();
        let (me, token) = (Arc::clone(self), cancel.clone());
        let handle = tokio::spawn(async move { me.run(run_id, cfg, backend, token).await });
        self.tasks.lock().unwrap().insert(run_id, Task { cancel, handle });
        Ok(())
    }

    async fn run(self: Arc<Self>, run_id: i64, cfg: BenchConfig, backend: Arc<dyn Backend>, cancel: CancellationToken) {
        let done = self.store.call(move |s| s.done_items(run_id)).await.unwrap_or_default();
        let todo: Vec<_> = bench_items(&cfg, &self.questions)
            .into_iter()
            .filter(|(q, item, b)| !done.contains(&(q.id.clone(), item.name().to_string(), *b)))
            .collect();
        let sem = Arc::new(Semaphore::new(cfg.concurrency.max(1) as usize));
        let mut ctx = RunContext::new(backend);
        ctx.sampling = self.sampling;
        ctx.stream = false;
        let mut set = JoinSet::new();
        for (q, item, budget) in todo {
            let (me, sem, ctx, cfg) = (Arc::clone(&self), Arc::clone(&sem), ctx.clone(), cfg.clone());
            set.spawn(async move {
                let _permit = sem.acquire_owned().await.expect("semaphore closed");
                let t0 = Instant::now();
                let res = match me.run_item(run_id, &cfg, &ctx, &q, item, budget).await {
                    // Deterministic per-request failure (e.g. prompt too long): retrying on resume
                    // would fail again, so record it and leave it out of the metrics.
                    Err(Error::Job(msg)) => {
                        warn!(run = run_id, question = %q.id, item = item.name(), budget, "item failed, skipped: {msg}");
                        let (qid, gpu) = (q.id.clone(), gpu(&ctx));
                        me.store
                            .call(move |s| {
                                s.mark_done(run_id, &qid, item.name(), budget, gpu.as_deref(), &json!({"failed": msg}))
                            })
                            .await
                            .map_err(db)
                    }
                    other => other,
                };
                me.durations.lock().unwrap().entry(run_id).or_default().push(t0.elapsed().as_secs_f64());
                res
            });
        }
        let outcome = loop {
            tokio::select! {
                _ = cancel.cancelled() => break Some(Err(None)),
                next = set.join_next() => match next {
                    None => break None,
                    Some(Ok(Ok(()))) => {}
                    Some(Ok(Err(e))) => break Some(Err(Some(e))),
                    Some(Err(join)) => break Some(Err(Some(Error::Internal(join.to_string())))),
                },
            }
        };
        set.shutdown().await; // the first failure (or Stop) cancels the rest
        let status = match outcome {
            None => "done",
            Some(Err(None)) => "stopped",
            // A dropped backend is recoverable (resume later); anything else is a bug.
            Some(Err(Some(Error::Backend(msg)))) => {
                self.errors.lock().unwrap().insert(run_id, msg);
                "paused"
            }
            Some(Err(Some(e))) => {
                self.errors.lock().unwrap().insert(run_id, format!("{e:?}"));
                "error"
            }
            Some(Ok(())) => unreachable!(),
        };
        match status {
            "done" | "stopped" => info!(run = run_id, "bench {status}"),
            "paused" => warn!(run = run_id, "bench paused, resume it once the backend is back: {}", self.error(run_id)),
            _ => error!(run = run_id, "bench failed: {}", self.error(run_id)),
        }
        let _ = self.store.call(move |s| s.set_status(run_id, status)).await;
    }

    fn error(&self, run_id: i64) -> String {
        self.errors.lock().unwrap().get(&run_id).cloned().unwrap_or_default()
    }

    async fn run_item(
        &self,
        run_id: i64,
        cfg: &BenchConfig,
        ctx: &RunContext,
        q: &Question,
        item: Item,
        budget: i64,
    ) -> Result<()> {
        let n = budget.max(0) as usize;
        let mut detail = json!({});
        let (res, rows) = match item {
            Item::Pool => {
                let res = run_sampling(ctx, q, n, Vote::BestOfN).await?;
                let rows = pool_rows(&q.id, &res.samples, &pool_budgets(budget), cfg.repeats.max(1) as usize, cfg.seed);
                (res, rows)
            }
            Item::Beam => {
                let res = run_beam(ctx, q, n, BeamOptions { baseline: false, ..BeamOptions::default() }).await?;
                detail["nodes"] = res.detail.get("nodes").cloned().unwrap_or_else(|| json!([]));
                let row =
                    ResultRow::new(&q.id, "beam", budget, f64::from(u8::from(res.correct)), res.tokens, res.seconds);
                (res, vec![row])
            }
            Item::Revisions => {
                let res = run_revisions(ctx, q, n).await?;
                let row = ResultRow::new(
                    &q.id,
                    "revisions",
                    budget,
                    f64::from(u8::from(res.correct)),
                    res.tokens,
                    res.seconds,
                );
                (res, vec![row])
            }
        };
        detail["final_answer"] = json!(res.final_answer);
        let (qid, gpu) = (q.id.clone(), gpu(ctx));
        self.store
            .call(move |s| {
                s.finish_item(run_id, &qid, item.name(), budget, &res.samples, &rows, gpu.as_deref(), &detail)
            })
            .await
            .map_err(db)
    }
}

fn gpu(ctx: &RunContext) -> Option<String> {
    ctx.backend.info().get("gpu").and_then(Value::as_str).map(String::from)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use futures::stream::{self, StreamExt};

    use super::*;
    use crate::backend::tests::Spy;
    use crate::backend::{GenRequest, GenStream};
    use crate::data::fixtures::qs;
    use crate::metrics::curves;
    use crate::mock::tests::mock;
    use crate::mock::MockBackend;

    const TOTAL: usize = 5 * 3;

    fn cfg() -> BenchConfig {
        BenchConfig {
            per_level: 1,
            pool_size: 4,
            beam_budgets: vec![4],
            revision_budgets: vec![2],
            concurrency: 2,
            repeats: 20,
            ..BenchConfig::default()
        }
    }

    fn runner() -> (Arc<BenchRunner>, Arc<Store>) {
        let store = Arc::new(Store::in_memory().unwrap());
        (BenchRunner::new(store.clone(), Arc::new(qs()), Sampling::default()), store)
    }

    /// The mock, failing every generation after the first `ok` with `err`, or whenever the
    /// prompt contains `bad`.
    struct Failing {
        inner: MockBackend,
        calls: AtomicUsize,
        ok: usize,
        bad: Option<String>,
        err: Error,
    }

    #[async_trait]
    impl Backend for Failing {
        fn kind(&self) -> &'static str {
            "mock"
        }
        fn info(&self) -> Value {
            self.inner.info()
        }
        fn generate(&self, req: GenRequest) -> GenStream {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let bad = self.bad.as_ref().is_some_and(|b| req.prompt.contains(b.as_str()));
            if n > self.ok || bad {
                return stream::once(futures::future::ready(Err(self.err.clone()))).boxed();
            }
            self.inner.generate(req)
        }
        async fn score(&self, p: &str, s: Vec<Vec<String>>) -> Result<Vec<Vec<f64>>> {
            self.inner.score(p, s).await
        }
    }

    fn flaky(ok: usize) -> Arc<dyn Backend> {
        Arc::new(Failing {
            inner: mock(),
            calls: AtomicUsize::new(0),
            ok,
            bad: None,
            err: Error::Backend("tunnel dropped".into()),
        })
    }

    #[tokio::test]
    async fn completes_and_rows_present() {
        let (r, store) = runner();
        let rid = r.start(cfg(), Arc::new(mock())).await.unwrap();
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "done");
        assert_eq!(store.done_items(rid).unwrap().len(), TOTAL);
        let c = curves(&store.rows(rid).unwrap());
        for m in ["majority", "bon", "pass@1", "beam", "revisions"] {
            assert!(c.contains_key(m), "{m}");
        }
        assert_eq!(c["bon"].keys().copied().collect::<Vec<_>>(), vec![1, 2, 4]);
        let p = r.progress(rid).await.unwrap();
        assert_eq!((p["done"].as_u64(), p["total"].as_u64()), (Some(TOTAL as u64), Some(TOTAL as u64)));
        assert_eq!(store.get_run(rid).unwrap().unwrap().config["mock"], true);
    }

    #[tokio::test]
    async fn backend_error_pauses_run() {
        let (r, store) = runner();
        let rid = r.start(cfg(), flaky(3)).await.unwrap();
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "paused");
        assert!(store.done_items(rid).unwrap().len() < TOTAL);
        assert!(r.progress(rid).await.unwrap()["error"].as_str().unwrap().contains("tunnel dropped"));
    }

    #[tokio::test]
    async fn resume_skips_done_items() {
        let (r, store) = runner();
        let rid = r.start(cfg(), flaky(3)).await.unwrap();
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "paused");
        let pools_done = store.done_items(rid).unwrap().iter().filter(|d| d.1 == "pool").count();
        let spy = Arc::new(Spy::new());
        r.resume(rid, spy.clone()).await.unwrap();
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "done");
        assert_eq!(store.done_items(rid).unwrap().len(), TOTAL);
        // A pool item is the only one asking for 4 whole solutions at once.
        let pool_calls = spy.requests().iter().filter(|r| r.n == 4 && r.stop.is_none()).count();
        assert_eq!(pool_calls, 5 - pools_done);
    }

    #[tokio::test]
    async fn resume_refuses_config_mismatch() {
        let (r, _) = runner();
        let rid = r.start(cfg(), Arc::new(mock())).await.unwrap();
        r.wait(rid).await;
        for key in ["prm_precision", "policy_dtype"] {
            let mut info = mock().info();
            info[key] = json!("4bit");
            let other = Arc::new(mock().with_info(info));
            assert_eq!(r.resume(rid, other).await, Err(ResumeError::ConfigMismatch(vec![key.to_string()])));
        }
        assert_eq!(r.resume(999, Arc::new(mock())).await, Err(ResumeError::NotFound));
    }

    #[tokio::test]
    async fn reference_run_only_pools() {
        let (r, store) = runner();
        let rid = r.start(BenchConfig { reference: true, ..cfg() }, Arc::new(mock())).await.unwrap();
        r.wait(rid).await;
        let kinds: BTreeSet<String> = store.done_items(rid).unwrap().into_iter().map(|d| d.1).collect();
        assert_eq!(kinds, BTreeSet::from(["pool".to_string()]));
    }

    #[test]
    fn config_rejects_bad_beam_budget() {
        let c = BenchConfig { beam_budgets: vec![6], ..BenchConfig::default() };
        assert_eq!(c.validate()[0].0, "beam_budgets");
        assert!(BenchConfig::default().validate().is_empty());
        assert!(serde_json::from_value::<BenchConfig>(json!({"methods": ["magic"]})).is_err());
    }

    #[tokio::test]
    async fn stop_marks_run_stopped_and_resumable() {
        let (r, store) = runner();
        let rid = r.start(cfg(), Arc::new(mock().with_delay(0.01))).await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        r.stop(rid);
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "stopped");
        r.resume(rid, Arc::new(mock())).await.unwrap();
        r.wait(rid).await;
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "done");
        assert_eq!(store.done_items(rid).unwrap().len(), TOTAL);
    }

    #[tokio::test]
    async fn job_error_fails_item_but_run_completes() {
        let (r, store) = runner();
        let bad = stratified_subset(&qs(), 1, 0)[0].clone();
        let be = Arc::new(Failing {
            inner: mock(),
            calls: AtomicUsize::new(0),
            ok: usize::MAX,
            bad: Some(bad.problem.clone()),
            err: Error::Job("context length exceeded".into()),
        });
        let rid = r.start(cfg(), be).await.unwrap();
        r.wait(rid).await;
        let p = r.progress(rid).await.unwrap();
        assert_eq!(store.get_run(rid).unwrap().unwrap().status, "done");
        assert_eq!((p["failed"].as_u64(), p["done"].as_u64()), (Some(3), Some(TOTAL as u64)));
        assert!(!store.rows(rid).unwrap().iter().any(|row| row.question_id == bad.id));
    }

    #[tokio::test]
    async fn never_requests_deltas_and_beam_skips_baseline() {
        let (r, _) = runner();
        let spy = Arc::new(Spy::new());
        let rid = r.start(cfg(), spy.clone()).await.unwrap();
        r.wait(rid).await;
        let flags = spy.deltas_flags();
        assert!(!flags.is_empty() && !flags.iter().any(|d| *d));

        let (r, _) = runner();
        let spy = Arc::new(Spy::new());
        let c = BenchConfig { methods: vec![Item::Beam], beam_budgets: vec![4], ..cfg() };
        let rid = r.start(c, spy.clone()).await.unwrap();
        r.wait(rid).await;
        assert_eq!(spy.plain_calls(), 0);
    }

    #[test]
    fn pool_budgets_are_powers_of_two_plus_size() {
        assert_eq!(pool_budgets(64), vec![1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(pool_budgets(6), vec![1, 2, 4, 6]);
    }
}
