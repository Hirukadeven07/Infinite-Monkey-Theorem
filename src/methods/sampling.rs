//! Parallel sampling: N independent samples aggregated by majority vote or PRM-weighted
//! best-of-N (the paper's "best-of-N weighted").

use std::time::Instant;

use futures::stream::{FuturesUnordered, StreamExt};
use serde_json::json;

use super::{answer_correct, emit_run_end, emit_run_start, finish_sample, finish_samples, RunContext, Tracker};
use crate::aggregate::{majority, weighted_vote};
use crate::backend::GenRequest;
use crate::prompts::solve_prompt;
use crate::schema::{Error, GenEvent, MethodResult, Question, Result, SampleRecord};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Vote {
    Majority,
    BestOfN,
}

impl Vote {
    pub fn name(self) -> &'static str {
        match self {
            Vote::Majority => "majority",
            Vote::BestOfN => "bon",
        }
    }
}

pub async fn run_sampling(ctx: &RunContext, q: &Question, n: usize, vote: Vote) -> Result<MethodResult> {
    if n < 1 {
        return Err(Error::Invalid("budget must be at least 1".into()));
    }
    emit_run_start(ctx, q, vote.name(), n);
    let mut tracker = Tracker::new(vote == Vote::BestOfN);
    let mut baseline_correct = false;
    let t0 = Instant::now();
    let req =
        GenRequest { prompt: solve_prompt(&q.problem), n, sampling: ctx.sampling, stop: None, deltas: ctx.stream };
    let mut stream = ctx.backend.generate(req);

    if !ctx.stream {
        // Bench: whole completions only, then one batched PRM call for the pool.
        let mut dones = vec![];
        while let Some(ev) = stream.next().await {
            if let GenEvent::Done(d) = ev? {
                dones.push(d);
            }
        }
        drop(stream);
        let mut records = finish_samples(ctx, q, dones, t0).await?;
        records.sort_by_key(|r| r.idx);
        for r in records {
            if r.idx == 0 {
                baseline_correct = r.correct;
            }
            tracker.add(ctx, r, true);
        }
    } else {
        // Samples are graded and PRM-scored as they finish, while the rest keep streaming.
        let mut pending = FuturesUnordered::new();
        let mut streaming = true;
        let mut on_done = |r: SampleRecord, tracker: &mut Tracker| {
            let first = (r.idx == 0).then(|| (r.answer.clone(), r.correct));
            tracker.add(ctx, r, true);
            if let Some((answer, correct)) = first {
                baseline_correct = correct;
                ctx.emit(json!({"type": "baseline", "answer": answer, "correct": correct}));
            }
        };
        while streaming || !pending.is_empty() {
            tokio::select! {
                ev = stream.next(), if streaming => match ev {
                    None => streaming = false,
                    Some(ev) => match ev? {
                        GenEvent::Delta { index, text } => {
                            ctx.emit(json!({"type": "sample_delta", "sample": index, "text": text}));
                        }
                        GenEvent::Done(d) => {
                            let secs = t0.elapsed().as_secs_f64();
                            pending.push(finish_sample(ctx, q, d.index, d.text, d.tokens, secs));
                        }
                    },
                },
                Some(rec) = pending.next(), if !pending.is_empty() => {
                    on_done(rec?, &mut tracker);
                }
            }
        }
    }

    let mut samples = tracker.samples.clone();
    samples.sort_by_key(|s| s.idx);
    let answers: Vec<Option<&str>> = samples.iter().map(|s| s.answer.as_deref()).collect();
    let maj = majority(&answers).map(String::from);
    let final_answer = match vote {
        Vote::Majority => maj.clone(),
        Vote::BestOfN => {
            let scores: Vec<Option<f64>> = samples.iter().map(SampleRecord::prm).collect();
            weighted_vote(&answers, &scores).map(String::from)
        }
    };
    let result = MethodResult {
        method: vote.name().into(),
        budget: n,
        correct: answer_correct(final_answer.as_deref(), &samples),
        final_answer,
        majority_answer: maj,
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
    use super::*;
    use crate::data::fixtures::qs;
    use crate::methods::test_support::{ctx_with_events, drain, types};

    #[tokio::test]
    async fn bon_runs_and_emits() {
        let (ctx, mut rx) = ctx_with_events();
        let res = run_sampling(&ctx, &qs()[0], 8, Vote::BestOfN).await.unwrap();
        assert_eq!(res.samples.len(), 8);
        assert!(res.samples.iter().all(|s| s.prm().is_some()));
        let ev = drain(&mut rx);
        let t = types(&ev);
        assert_eq!((t[0].as_str(), t.last().unwrap().as_str()), ("run_start", "run_end"));
        assert_eq!(t.iter().filter(|x| *x == "sample_done").count(), 8);
        assert_eq!(t.iter().filter(|x| *x == "tally").count(), 8);
        assert_eq!(ev.last().unwrap()["final_answer"], json!(res.final_answer));
        let answers: Vec<Option<&str>> = res.samples.iter().map(|s| s.answer.as_deref()).collect();
        let scores: Vec<Option<f64>> = res.samples.iter().map(SampleRecord::prm).collect();
        assert_eq!(res.final_answer.as_deref(), weighted_vote(&answers, &scores));
        // The streamed delta precedes its sample's completion.
        assert!(t.iter().position(|x| x == "sample_delta") < t.iter().position(|x| x == "sample_done"));
    }

    #[tokio::test]
    async fn majority_final_matches_aggregate_and_tokens_counted() {
        let (ctx, _rx) = ctx_with_events();
        let res = run_sampling(&ctx, &qs()[0], 8, Vote::Majority).await.unwrap();
        let answers: Vec<Option<&str>> = res.samples.iter().map(|s| s.answer.as_deref()).collect();
        assert_eq!(res.final_answer.as_deref(), majority(&answers));
        assert_eq!(res.majority_answer, res.final_answer);
        assert!(res.tokens > 0 && res.tokens == res.samples.iter().map(|s| s.tokens).sum::<i64>());
    }

    #[tokio::test]
    async fn agg_curve_and_baseline() {
        let (ctx, mut rx) = ctx_with_events();
        let res = run_sampling(&ctx, &qs()[0], 6, Vote::Majority).await.unwrap();
        let ev = drain(&mut rx);
        let curve = ev.iter().rfind(|e| e["type"] == "agg_curve").unwrap();
        let ks: Vec<u64> = curve["points"].as_array().unwrap().iter().map(|p| p["k"].as_u64().unwrap()).collect();
        assert_eq!(ks, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(curve["points"][5]["correct"], json!(res.correct));
        let base: Vec<_> = ev.iter().filter(|e| e["type"] == "baseline").collect();
        assert_eq!(base.len(), 1);
        assert_eq!(base[0]["correct"], json!(res.samples[0].correct));
        assert_eq!(res.detail["baseline_correct"], json!(res.samples[0].correct));
    }

    #[tokio::test]
    async fn events_carry_answer_keys_for_highlighting() {
        let (ctx, mut rx) = ctx_with_events();
        let res = run_sampling(&ctx, &qs()[0], 6, Vote::BestOfN).await.unwrap();
        let ev = drain(&mut rx);
        for e in ev.iter().filter(|e| e["type"] == "sample_done") {
            assert_eq!(e["key"], json!(crate::aggregate::answer_key(e["answer"].as_str())));
        }
        assert_eq!(ev.last().unwrap()["final_key"], json!(crate::aggregate::answer_key(res.final_answer.as_deref())));
    }

    #[tokio::test]
    async fn quiet_mode_batches_prm_and_matches_streamed() {
        let (ctx, _rx) = ctx_with_events();
        let streamed = run_sampling(&ctx, &qs()[0], 8, Vote::BestOfN).await.unwrap();
        let spy = std::sync::Arc::new(crate::backend::tests::Spy::new());
        let (mut quiet_ctx, mut rx) = ctx_with_events();
        quiet_ctx.backend = spy.clone();
        quiet_ctx.stream = false;
        let quiet = run_sampling(&quiet_ctx, &qs()[0], 8, Vote::BestOfN).await.unwrap();
        assert_eq!(spy.deltas_flags(), vec![false]);
        assert_eq!(spy.score_calls(), 1);
        assert!(!types(&drain(&mut rx)).contains(&"sample_delta".to_string()));
        let a = |r: &MethodResult| r.samples.iter().map(|s| s.answer.clone()).collect::<Vec<_>>();
        assert_eq!(a(&quiet), a(&streamed));
        assert_eq!((quiet.final_answer, quiet.tokens), (streamed.final_answer, streamed.tokens));
    }
}
