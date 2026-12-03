//! The test-time scaling methods and their shared plumbing: run context, sample finishing,
//! and live tally/curve tracking. Every method streams events through `ctx.emit`.

pub mod beam;
pub mod revisions;
pub mod sampling;

use std::sync::Arc;
use std::time::Instant;

use futures::future::join_all;
use serde_json::{json, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::aggregate::{answer_key, tally, TallyEntry, NO_ANSWER};
use crate::backend::Backend;
use crate::grading::{extract_boxed, is_correct};
use crate::prompts::split_steps;
use crate::schema::{round_to, Done, MethodResult, Question, Result, SampleRecord, Sampling};

pub use beam::run_beam;
pub use revisions::run_revisions;
pub use sampling::{run_sampling, Vote};

#[derive(Clone)]
pub struct RunContext {
    pub backend: Arc<dyn Backend>,
    pub sampling: Sampling,
    /// Where live events go; `None` drops them (bench runs).
    pub events: Option<UnboundedSender<Value>>,
    /// False (bench): no token deltas, PRM scoring batched per pool.
    pub stream: bool,
}

impl RunContext {
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        RunContext { backend, sampling: Sampling::default(), events: None, stream: true }
    }

    pub fn emit(&self, event: Value) {
        if let Some(tx) = &self.events {
            let _ = tx.send(event);
        }
    }
}

/// Grading is pure and fast; this is the one place methods call it.
pub fn grade(answer: Option<&str>, gold: &str) -> bool {
    is_correct(answer, gold)
}

/// Extract, grade and PRM-score one completed sample.
pub async fn finish_sample(
    ctx: &RunContext,
    q: &Question,
    idx: usize,
    text: String,
    tokens: i64,
    seconds: f64,
) -> Result<SampleRecord> {
    let answer = extract_boxed(&text);
    let correct = grade(answer.as_deref(), &q.answer);
    let steps = split_steps(&text);
    let prm_steps =
        if steps.is_empty() { None } else { ctx.backend.score(&q.problem, vec![steps]).await?.into_iter().next() };
    Ok(SampleRecord { idx, text, answer, correct, prm_steps, tokens, seconds: round_to(seconds, 3) })
}

/// Batch version of `finish_sample`: one PRM call for the whole pool.
pub async fn finish_samples(
    ctx: &RunContext,
    q: &Question,
    dones: Vec<Done>,
    t0: Instant,
) -> Result<Vec<SampleRecord>> {
    let seconds = round_to(t0.elapsed().as_secs_f64(), 3);
    let steps: Vec<Vec<String>> = dones.iter().map(|d| split_steps(&d.text)).collect();
    let scorable: Vec<Vec<String>> = steps.iter().filter(|s| !s.is_empty()).cloned().collect();
    let mut scored =
        if scorable.is_empty() { vec![] } else { ctx.backend.score(&q.problem, scorable).await? }.into_iter();
    Ok(dones
        .into_iter()
        .zip(steps)
        .map(|(d, s)| {
            let answer = extract_boxed(&d.text);
            SampleRecord {
                idx: d.index,
                correct: grade(answer.as_deref(), &q.answer),
                answer,
                prm_steps: if s.is_empty() { None } else { scored.next() },
                text: d.text,
                tokens: d.tokens,
                seconds,
            }
        })
        .collect())
}

/// Whether the aggregated answer is correct: some sample in its group was graded correct.
pub fn answer_correct(answer: Option<&str>, samples: &[SampleRecord]) -> bool {
    let key = answer_key(answer);
    key.is_some() && samples.iter().any(|s| s.correct && answer_key(s.answer.as_deref()) == key)
}

fn winner_correct(entries: &[TallyEntry]) -> bool {
    entries.first().is_some_and(|e| e.answer != NO_ANSWER && e.correct)
}

/// Collects completed samples in completion order and emits the live views.
pub struct Tracker {
    weighted: bool,
    pub samples: Vec<SampleRecord>,
    points: Vec<Value>,
    pub tokens: i64,
    t0: Instant,
}

impl Tracker {
    pub fn new(weighted: bool) -> Self {
        Tracker { weighted, samples: vec![], points: vec![], tokens: 0, t0: Instant::now() }
    }

    pub fn elapsed(&self) -> f64 {
        round_to(self.t0.elapsed().as_secs_f64(), 3)
    }

    fn entries(&self) -> Vec<TallyEntry> {
        let answers: Vec<Option<&str>> = self.samples.iter().map(|s| s.answer.as_deref()).collect();
        let scores: Vec<Option<f64>> = self.samples.iter().map(SampleRecord::prm).collect();
        let correct: Vec<bool> = self.samples.iter().map(|s| s.correct).collect();
        tally(&answers, self.weighted.then_some(&scores[..]), &correct)
    }

    /// `count_tokens = false` when the caller accounts generation cost itself (beam search, where
    /// a completed beam's tokens are shared with its ancestors).
    pub fn add(&mut self, ctx: &RunContext, s: SampleRecord, count_tokens: bool) {
        if count_tokens {
            self.tokens += s.tokens;
        }
        ctx.emit(json!({"type": "sample_done", "sample": s.idx, "answer": s.answer,
                        "key": answer_key(s.answer.as_deref()), "correct": s.correct, "prm": s.prm(),
                        "tokens": s.tokens}));
        self.samples.push(s);
        let entries = self.entries();
        ctx.emit(json!({"type": "tally", "entries": entries}));
        self.points.push(json!({"k": self.samples.len(), "correct": winner_correct(&entries)}));
        ctx.emit(json!({"type": "agg_curve", "points": self.points}));
        self.stats(ctx);
    }

    pub fn stats(&self, ctx: &RunContext) {
        ctx.emit(json!({"type": "stats", "tokens": self.tokens, "seconds": self.elapsed()}));
    }
}

pub fn emit_run_start(ctx: &RunContext, q: &Question, method: &str, budget: usize) {
    ctx.emit(json!({"type": "run_start", "method": method, "budget": budget, "question": q}));
}

pub fn emit_run_end(ctx: &RunContext, r: &MethodResult) {
    ctx.emit(json!({"type": "run_end", "final_answer": r.final_answer,
                    "final_key": answer_key(r.final_answer.as_deref()), "correct": r.correct,
                    "majority_answer": r.majority_answer, "tokens": r.tokens, "seconds": r.seconds}));
}

/// Run futures concurrently and keep their results in order, failing on the first error.
pub async fn all<T>(futs: impl IntoIterator<Item = impl std::future::Future<Output = Result<T>>>) -> Result<Vec<T>> {
    join_all(futs).await.into_iter().collect()
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::mock::tests::mock;
    use tokio::sync::mpsc;

    pub fn ctx_with_events() -> (RunContext, mpsc::UnboundedReceiver<Value>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut ctx = RunContext::new(Arc::new(mock()));
        ctx.events = Some(tx);
        (ctx, rx)
    }

    pub fn drain(rx: &mut mpsc::UnboundedReceiver<Value>) -> Vec<Value> {
        let mut out = vec![];
        while let Ok(e) = rx.try_recv() {
            out.push(e);
        }
        out
    }

    pub fn types(events: &[Value]) -> Vec<String> {
        events.iter().map(|e| e["type"].as_str().unwrap().to_string()).collect()
    }
}
