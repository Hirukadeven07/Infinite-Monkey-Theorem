//! Sequential revisions: a chain of N attempts, each shown the previous (up to 4) attempts and
//! asked to correct them.
//!
//! The paper fine-tuned a revision model and picked answers with a trained verifier; here the
//! revisions are prompted and the final answer is a PRM-weighted vote over the chain (plain
//! majority is reported too).

use std::time::Instant;

use futures::StreamExt;
use serde_json::json;

use super::{answer_correct, emit_run_end, emit_run_start, finish_sample, RunContext, Tracker};
use crate::aggregate::{majority, weighted_vote};
use crate::backend::GenRequest;
use crate::prompts::{revision_prompt, solve_prompt};
use crate::schema::{Error, GenEvent, MethodResult, Question, Result, SampleRecord};

pub async fn run_revisions(ctx: &RunContext, q: &Question, n: usize) -> Result<MethodResult> {
    if n < 1 {
        return Err(Error::Invalid("budget must be at least 1".into()));
    }
    emit_run_start(ctx, q, "revisions", n);
    let mut tracker = Tracker::new(true);
    let mut texts: Vec<String> = vec![];
    let mut baseline_correct = false;
    for i in 0..n {
        let prompt = if i == 0 { solve_prompt(&q.problem) } else { revision_prompt(&q.problem, &texts) };
        let t0 = Instant::now();
        let mut done = None;
        let mut stream =
            ctx.backend.generate(GenRequest { prompt, n: 1, sampling: ctx.sampling, stop: None, deltas: ctx.stream });
        while let Some(ev) = stream.next().await {
            match ev? {
                GenEvent::Delta { text, .. } => ctx.emit(json!({"type": "sample_delta", "sample": i, "text": text})),
                GenEvent::Done(d) => done = Some(d),
            }
        }
        drop(stream);
        let done = done.ok_or_else(|| Error::Internal("backend finished without a completion".into()))?;
        texts.push(done.text.clone());
        let record = finish_sample(ctx, q, i, done.text, done.tokens, t0.elapsed().as_secs_f64()).await?;
        let (answer, correct) = (record.answer.clone(), record.correct);
        tracker.add(ctx, record, true);
        if i == 0 {
            baseline_correct = correct;
            ctx.emit(json!({"type": "baseline", "answer": answer, "correct": correct}));
        }
    }

    let samples = tracker.samples.clone();
    let answers: Vec<Option<&str>> = samples.iter().map(|s| s.answer.as_deref()).collect();
    let scores: Vec<Option<f64>> = samples.iter().map(SampleRecord::prm).collect();
    let final_answer = weighted_vote(&answers, &scores).map(String::from);
    let result = MethodResult {
        method: "revisions".into(),
        budget: n,
        correct: answer_correct(final_answer.as_deref(), &samples),
        majority_answer: majority(&answers).map(String::from),
        final_answer,
        tokens: tracker.tokens,
        seconds: tracker.elapsed(),
        samples,
        detail: json!({"baseline_correct": baseline_correct}),
    };
    emit_run_end(ctx, &result);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::tests::Spy;
    use crate::data::fixtures::qs;
    use crate::methods::test_support::{ctx_with_events, drain};

    #[tokio::test]
    async fn sequential_chain() {
        let (ctx, mut rx) = ctx_with_events();
        let res = run_revisions(&ctx, &qs()[0], 4).await.unwrap();
        assert_eq!(res.samples.iter().map(|s| s.idx).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        let ev = drain(&mut rx);
        let order: Vec<u64> = ev
            .iter()
            .filter(|e| e["type"] == "sample_delta" || e["type"] == "sample_done")
            .map(|e| e["sample"].as_u64().unwrap())
            .collect();
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(order, sorted, "attempt i finishes before i+1 starts");
        let answers: Vec<Option<&str>> = res.samples.iter().map(|s| s.answer.as_deref()).collect();
        let scores: Vec<Option<f64>> = res.samples.iter().map(SampleRecord::prm).collect();
        assert_eq!(res.final_answer.as_deref(), weighted_vote(&answers, &scores));
        assert_eq!(res.majority_answer.as_deref(), majority(&answers));
        let base: Vec<_> = ev.iter().filter(|e| e["type"] == "baseline").collect();
        assert_eq!(base.len(), 1);
        assert_eq!(base[0]["correct"], json!(res.samples[0].correct));
        assert_eq!(ev.last().unwrap()["type"], "run_end");
    }

    #[tokio::test]
    async fn revision_prompt_receives_previous() {
        let spy = Arc::new(Spy::new());
        let (mut ctx, _rx) = ctx_with_events();
        ctx.backend = spy.clone();
        run_revisions(&ctx, &qs()[0], 3).await.unwrap();
        let seen = spy.prompts();
        assert_eq!(seen.len(), 3);
        assert!(!seen[0].contains("Previous attempt") && seen[2].contains("Previous attempt 2:"));
    }
}
