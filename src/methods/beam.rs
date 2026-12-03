//! PRM-guided beam search over reasoning steps (the paper's beam search).
//!
//! Step 0 samples N first steps from the root. Each later step keeps the N/M best incomplete
//! beams by last-step PRM score and expands each with M continuations, so every step spends N
//! generations. Beams that reach a final answer (EOS or a \boxed{}) are set aside; the final
//! answer is a PRM-weighted vote over them.

use std::time::Instant;

use futures::StreamExt;
use serde::Serialize;
use serde_json::json;

use super::{all, answer_correct, emit_run_end, emit_run_start, finish_sample, grade, RunContext, Tracker};
use crate::aggregate::{majority, weighted_vote};
use crate::backend::GenRequest;
use crate::grading::extract_boxed;
use crate::prompts::{solve_prompt, split_steps};
use crate::schema::{round_to, Done, Error, GenEvent, MethodResult, Question, Result, SampleRecord};

pub const BEAM_WIDTH: usize = 4;

#[derive(Debug, Clone)]
pub struct BeamOptions {
    /// Continuations per kept beam (M).
    pub m: usize,
    pub max_steps: usize,
    /// Keeps each path (plus problem and template) inside the PRM's 4096-token context.
    pub max_path_tokens: i64,
    /// False skips the extra plain sample (the bench reads pass@1 from the sampling pool).
    pub baseline: bool,
}

impl Default for BeamOptions {
    fn default() -> Self {
        BeamOptions { m: BEAM_WIDTH, max_steps: 40, max_path_tokens: 3500, baseline: true }
    }
}

#[derive(Debug, Clone, Serialize)]
struct Node {
    id: String,
    parent: Option<String>,
    text: String,
    score: f64,
    kept: bool,
    complete: bool,
    /// Tokens along the path from the root.
    tokens: i64,
}

impl Node {
    /// The node as the live view sees it (no token count).
    fn view(&self) -> serde_json::Value {
        json!({"id": self.id, "parent": self.parent, "text": self.text, "score": self.score,
               "kept": self.kept, "complete": self.complete})
    }
}

async fn expand(ctx: &RunContext, prompt: String, n: usize, stop: bool) -> Result<Vec<Done>> {
    let mut stream = ctx.backend.generate(GenRequest {
        prompt,
        n,
        sampling: ctx.sampling,
        stop: stop.then(|| vec!["\n\n".to_string()]),
        deltas: false,
    });
    let mut out = vec![];
    while let Some(ev) = stream.next().await {
        if let GenEvent::Done(d) = ev? {
            out.push(d);
        }
    }
    out.sort_by_key(|d| d.index);
    Ok(out)
}

async fn baseline(ctx: &RunContext, q: &Question, prefix: String) -> Result<SampleRecord> {
    let t0 = Instant::now();
    let d = expand(ctx, prefix, 1, false)
        .await?
        .into_iter()
        .next()
        .ok_or_else(|| Error::Internal("backend finished without a completion".into()))?;
    let rec = finish_sample(ctx, q, 0, d.text, d.tokens, t0.elapsed().as_secs_f64()).await?;
    ctx.emit(json!({"type": "baseline", "answer": rec.answer, "correct": rec.correct}));
    Ok(rec)
}

pub async fn run_beam(ctx: &RunContext, q: &Question, n: usize, opts: BeamOptions) -> Result<MethodResult> {
    let m = opts.m;
    if m < 1 || n < m || !n.is_multiple_of(m) {
        return Err(Error::Invalid(format!("beam budget must be a multiple of the beam width {m} and at least {m}")));
    }
    emit_run_start(ctx, q, "beam", n);
    let prefix = solve_prompt(&q.problem);
    let search = search(ctx, q, n, &opts, &prefix);
    let (mut tracker, all_nodes, base) = if opts.baseline {
        let (s, b) = tokio::try_join!(search, baseline(ctx, q, prefix.clone()))?;
        (s.0, s.1, Some(b))
    } else {
        let s = search.await?;
        (s.0, s.1, None)
    };

    tracker.samples.sort_by_key(|s| s.idx);
    let samples = tracker.samples.clone();
    let answers: Vec<Option<&str>> = samples.iter().map(|s| s.answer.as_deref()).collect();
    let scores: Vec<Option<f64>> = samples.iter().map(SampleRecord::prm).collect();
    let final_answer = weighted_vote(&answers, &scores).map(String::from);
    let result = MethodResult {
        method: "beam".into(),
        budget: n,
        correct: answer_correct(final_answer.as_deref(), &samples),
        majority_answer: majority(&answers).map(String::from),
        final_answer,
        tokens: tracker.tokens,
        seconds: tracker.elapsed(),
        samples,
        detail: json!({"nodes": all_nodes, "beam_width": m, "baseline_correct": base.map(|b| b.correct)}),
    };
    emit_run_end(ctx, &result);
    Ok(result)
}

async fn search(
    ctx: &RunContext,
    q: &Question,
    n: usize,
    opts: &BeamOptions,
    prefix: &str,
) -> Result<(Tracker, Vec<Node>)> {
    let keep = n / opts.m;
    let mut tracker = Tracker::new(true);
    let t0 = Instant::now();
    let mut all_nodes: Vec<Node> = vec![];
    let mut completed = 0usize;
    let root = Node {
        id: "root".into(),
        parent: None,
        text: String::new(),
        score: 0.0,
        kept: false,
        complete: false,
        tokens: 0,
    };
    let mut active = vec![root];
    for t in 0..opts.max_steps {
        if active.is_empty() {
            break;
        }
        let groups: Vec<(Node, Vec<Done>)> = if t == 0 {
            vec![(active[0].clone(), expand(ctx, prefix.to_string(), n, true).await?)]
        } else {
            let results = all(active.iter().map(|b| expand(ctx, format!("{prefix}{}", b.text), opts.m, true))).await?;
            active.iter().cloned().zip(results).collect()
        };
        let mut children: Vec<Node> = vec![];
        for (parent, dones) in groups {
            for d in dones {
                let tokens = parent.tokens + d.tokens;
                children.push(Node {
                    id: format!("s{t}-{}", children.len()),
                    parent: (parent.id != "root").then(|| parent.id.clone()),
                    text: format!("{}{}{}", parent.text, d.text, if d.finished { "" } else { "\n\n" }),
                    score: 0.0,
                    kept: false,
                    complete: d.finished || extract_boxed(&d.text).is_some() || tokens >= opts.max_path_tokens,
                    tokens,
                });
                tracker.tokens += d.tokens;
            }
        }
        let step_lists: Vec<Vec<String>> = children.iter().map(|c| split_steps(&c.text)).collect();
        let to_score: Vec<Vec<String>> = step_lists.iter().filter(|s| !s.is_empty()).cloned().collect();
        let mut scored =
            if to_score.is_empty() { vec![] } else { ctx.backend.score(&q.problem, to_score).await? }.into_iter();
        let mut prm_steps: Vec<Option<Vec<f64>>> = vec![];
        for (c, steps) in children.iter_mut().zip(&step_lists) {
            let ps = if steps.is_empty() { None } else { scored.next() };
            c.score = ps.as_ref().and_then(|p| p.last().copied()).unwrap_or(0.0);
            prm_steps.push(ps);
        }
        let mut incomplete: Vec<usize> = (0..children.len()).filter(|&i| !children[i].complete).collect();
        // Stable sort: ties keep generation order, as Python's sorted() does.
        incomplete
            .sort_by(|&a, &b| children[b].score.partial_cmp(&children[a].score).unwrap_or(std::cmp::Ordering::Equal));
        incomplete.truncate(keep);
        for &i in &incomplete {
            children[i].kept = true;
        }
        active = incomplete.iter().map(|&i| children[i].clone()).collect();
        ctx.emit(json!({"type": "beam_step", "step": t, "nodes": children.iter().map(Node::view).collect::<Vec<_>>()}));
        for (c, ps) in children.iter().zip(prm_steps) {
            if c.complete {
                completed += 1;
                record(ctx, q, &mut tracker, c, ps, completed - 1, t0);
            }
        }
        all_nodes.extend(children);
        tracker.stats(ctx);
        if completed >= n {
            break;
        }
    }
    if completed == 0 {
        for (i, c) in active.iter().enumerate() {
            let steps = split_steps(&c.text);
            let ps = if steps.is_empty() {
                None
            } else {
                ctx.backend.score(&q.problem, vec![steps]).await?.into_iter().next()
            };
            record(ctx, q, &mut tracker, c, ps, i, t0);
        }
    }
    Ok((tracker, all_nodes))
}

fn record(
    ctx: &RunContext,
    q: &Question,
    tracker: &mut Tracker,
    node: &Node,
    prm_steps: Option<Vec<f64>>,
    idx: usize,
    t0: Instant,
) {
    let answer = extract_boxed(&node.text);
    let correct = grade(answer.as_deref(), &q.answer);
    let rec = SampleRecord {
        idx,
        text: node.text.clone(),
        answer,
        correct,
        prm_steps,
        tokens: node.tokens,
        seconds: round_to(t0.elapsed().as_secs_f64(), 3),
    };
    tracker.add(ctx, rec, false);
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use super::*;
    use crate::backend::tests::Spy;
    use crate::data::fixtures::qs;
    use crate::methods::test_support::{ctx_with_events, drain};
    use crate::mock::tests::mock;

    fn opts(m: usize) -> BeamOptions {
        BeamOptions { m, ..BeamOptions::default() }
    }

    #[tokio::test]
    async fn completes_and_emits_steps() {
        let (ctx, mut rx) = ctx_with_events();
        let res = run_beam(&ctx, &qs()[0], 8, opts(4)).await.unwrap();
        let ev = drain(&mut rx);
        let steps: Vec<_> = ev.iter().filter(|e| e["type"] == "beam_step").collect();
        assert!(!steps.is_empty());
        for s in &steps {
            assert!(s["nodes"].as_array().unwrap().iter().filter(|n| n["kept"] == true).count() <= 2);
        }
        let first = steps[0]["nodes"].as_array().unwrap();
        assert_eq!(first.len(), 8);
        assert!(first.iter().all(|n| n["parent"].is_null()));
        let kept: HashSet<&str> =
            first.iter().filter(|n| n["kept"] == true).map(|n| n["id"].as_str().unwrap()).collect();
        for n in steps[1]["nodes"].as_array().unwrap() {
            assert!(kept.contains(n["parent"].as_str().unwrap()));
        }
        assert!(res.final_answer.is_some() && !res.samples.is_empty());
        let answers: Vec<Option<&str>> = res.samples.iter().map(|s| s.answer.as_deref()).collect();
        let scores: Vec<Option<f64>> = res.samples.iter().map(SampleRecord::prm).collect();
        assert_eq!(res.final_answer.as_deref(), weighted_vote(&answers, &scores));
        assert!(ev.iter().any(|e| e["type"] == "baseline"));
        assert_eq!(ev.last().unwrap()["type"], "run_end");
        assert!(res.tokens > 0 && !res.detail["nodes"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn budget_validation() {
        let (ctx, _rx) = ctx_with_events();
        assert!(matches!(run_beam(&ctx, &qs()[0], 6, opts(4)).await, Err(Error::Invalid(_))));
        assert!(matches!(run_beam(&ctx, &qs()[0], 2, opts(4)).await, Err(Error::Invalid(_))));
    }

    #[tokio::test]
    async fn respects_max_steps() {
        let (mut ctx, mut rx) = ctx_with_events();
        ctx.backend = Arc::new(mock().with_steps(50));
        let res = run_beam(&ctx, &qs()[0], 4, BeamOptions { max_steps: 3, ..opts(4) }).await.unwrap();
        assert_eq!(drain(&mut rx).iter().filter(|e| e["type"] == "beam_step").count(), 3);
        assert!(!res.samples.is_empty(), "falls back to the active beams");
    }

    #[tokio::test]
    async fn caps_path_tokens() {
        let (mut ctx, mut rx) = ctx_with_events();
        ctx.backend = Arc::new(mock().with_steps(50));
        let res = run_beam(&ctx, &qs()[0], 4, BeamOptions { max_path_tokens: 20, ..opts(4) }).await.unwrap();
        assert!(drain(&mut rx).iter().filter(|e| e["type"] == "beam_step").count() < 10);
        assert!(!res.samples.is_empty());
    }

    #[test]
    fn paths_fit_the_prm_context() {
        // Qwen2.5-Math-PRM-7B has max_position_embeddings=4096; the path plus problem and chat
        // template must stay inside it.
        assert!(BeamOptions::default().max_path_tokens <= 3584);
    }

    #[tokio::test]
    async fn without_baseline_skips_plain_sample() {
        let spy = Arc::new(Spy::new());
        let (mut ctx, mut rx) = ctx_with_events();
        ctx.backend = spy.clone();
        let res = run_beam(&ctx, &qs()[0], 4, BeamOptions { baseline: false, ..opts(4) }).await.unwrap();
        assert_eq!(spy.plain_calls(), 0);
        assert!(!res.samples.is_empty());
        assert!(!drain(&mut rx).iter().any(|e| e["type"] == "baseline"));
        assert!(res.detail["baseline_correct"].is_null());
    }

    #[tokio::test]
    async fn never_requests_deltas() {
        let spy = Arc::new(Spy::new());
        let (mut ctx, _rx) = ctx_with_events();
        ctx.backend = spy.clone();
        run_beam(&ctx, &qs()[0], 8, opts(4)).await.unwrap();
        let flags = spy.deltas_flags();
        assert!(!flags.is_empty() && !flags.iter().any(|d| *d));
    }
}
