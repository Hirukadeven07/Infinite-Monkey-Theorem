//! A deterministic fake policy + PRM, for tests and for trying the UI without a GPU.
//!
//! Accuracy falls with MATH difficulty level, wrong answers cluster on a few values (so votes
//! matter), and the fake PRM scores correct final steps higher than wrong ones (so the verifier
//! methods have something to work with). Nothing here reflects a real model. Outputs are the
//! same as the Python version's for the same seed.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, StreamExt};
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::aggregate::answer_key;
use crate::backend::{Backend, GenRequest, GenStream};
use crate::grading::extract_boxed;
use crate::prompts::split_steps;
use crate::pyrand::PyRandom;
use crate::schema::{Done, GenEvent, Question, Result};

const ASSISTANT_MARK: &str = "</think>\n\n";
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\S+\s*|\s+").unwrap());

fn p_correct(level: i64) -> f64 {
    match level {
        1 => 0.8,
        2 => 0.65,
        3 => 0.5,
        4 => 0.35,
        5 => 0.2,
        _ => 0.5,
    }
}

/// `random.Random(int(sha256("\x1f".join(parts))[:16], 16))`.
fn rng(parts: &[&str]) -> PyRandom {
    let digest = Sha256::digest(parts.join("\x1f").as_bytes());
    PyRandom::new(u64::from_be_bytes(digest[..8].try_into().unwrap()))
}

#[derive(Clone)]
pub struct MockBackend {
    questions: Arc<Vec<Question>>,
    pub seed: i64,
    /// Seconds to wait between streamed words.
    pub delay: f64,
    pub steps: usize,
    info: Value,
}

impl MockBackend {
    pub fn new(questions: Arc<Vec<Question>>) -> Self {
        MockBackend {
            questions,
            seed: 0,
            delay: 0.0,
            steps: 4,
            info: json!({"policy_model": "mock", "policy_dtype": "mock", "prm_model": "mock",
                         "prm_precision": "mock", "gpu": "none", "vllm_version": "mock", "mock": true}),
        }
    }

    pub fn with_delay(mut self, delay: f64) -> Self {
        self.delay = delay;
        self
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_info(mut self, info: Value) -> Self {
        self.info = info;
        self
    }

    fn question(&self, text: &str) -> Question {
        self.questions.iter().find(|q| text.contains(&q.problem)).cloned().unwrap_or_else(|| {
            // Custom questions typed into the UI: pretend they are medium difficulty with answer 42.
            Question {
                id: "custom".into(),
                problem: String::new(),
                answer: "42".into(),
                level: 3,
                subject: "custom".into(),
            }
        })
    }

    /// Three plausible-looking wrong answers that are never equivalent to the gold one.
    pub fn wrong_answers(&self, q: &Question) -> Vec<&'static str> {
        let gold = answer_key(Some(&q.answer));
        ["-1", "0", "7", "12"].into_iter().filter(|w| answer_key(Some(w)) != gold).take(3).collect()
    }

    fn answer(&self, q: &Question, rng: &mut PyRandom) -> String {
        if rng.random() < p_correct(q.level) {
            return q.answer.clone();
        }
        rng.choice(&self.wrong_answers(q)).to_string()
    }

    fn step_text(&self, q: &Question, k: usize, rng_parts: &[&str]) -> String {
        if k < self.steps {
            return format!("Step {k}: mock reasoning about the problem, part {k}.");
        }
        format!("So the answer is \\boxed{{{}}}.", self.answer(q, &mut rng(rng_parts)))
    }

    fn completion(&self, prompt: &str, index: usize, stop: Option<&[String]>) -> (String, bool) {
        let q = self.question(prompt);
        let prefix = prompt.rsplit_once(ASSISTANT_MARK).map_or(prompt, |(_, p)| p);
        let done = split_steps(prefix).len();
        let (seed, idx) = (self.seed.to_string(), index.to_string());
        let parts = [seed.as_str(), prompt, idx.as_str()];
        if stop.is_some_and(|s| s.iter().any(|x| x == "\n\n")) {
            let k = done + 1;
            return (self.step_text(&q, k, &parts), k >= self.steps);
        }
        let texts: Vec<String> = (done + 1..=self.steps).map(|k| self.step_text(&q, k, &parts)).collect();
        (texts.join("\n\n"), true)
    }
}

#[async_trait]
impl Backend for MockBackend {
    fn kind(&self) -> &'static str {
        "mock"
    }

    fn info(&self) -> Value {
        self.info.clone()
    }

    fn generate(&self, req: GenRequest) -> GenStream {
        let outs: Vec<(String, bool)> =
            (0..req.n).map(|i| self.completion(&req.prompt, i, req.stop.as_deref())).collect();
        let words: Vec<Vec<&str>> =
            outs.iter().map(|(t, _)| WORD_RE.find_iter(t).map(|m| m.as_str()).collect()).collect();
        // One round = one word for every unfinished sample; the delay comes after each round.
        let mut rounds: Vec<Vec<GenEvent>> = Vec::new();
        let mut pos = vec![0usize; req.n];
        let mut pending: Vec<usize> = (0..req.n).collect();
        while !pending.is_empty() {
            let mut round = Vec::new();
            for &i in &pending {
                if pos[i] < words[i].len() {
                    if req.deltas {
                        round.push(GenEvent::Delta { index: i, text: words[i][pos[i]].to_string() });
                    }
                    pos[i] += 1;
                }
                if pos[i] >= words[i].len() {
                    let (text, finished) = &outs[i];
                    let tokens = text.split_whitespace().count() as i64;
                    round.push(GenEvent::Done(Done { index: i, text: text.clone(), tokens, finished: *finished }));
                }
            }
            pending.retain(|&i| pos[i] < words[i].len());
            rounds.push(round);
        }
        let delay = Duration::from_secs_f64(self.delay.max(0.0));
        stream::iter(rounds)
            .then(move |round| async move {
                if delay.is_zero() {
                    tokio::task::yield_now().await;
                } else {
                    tokio::time::sleep(delay).await;
                }
                stream::iter(round.into_iter().map(Ok))
            })
            .flatten()
            .boxed()
    }

    async fn score(&self, problem: &str, solutions: Vec<Vec<String>>) -> Result<Vec<Vec<f64>>> {
        let gold = answer_key(Some(&self.question(problem).answer));
        let seed = self.seed.to_string();
        let out = solutions
            .iter()
            .map(|steps| {
                steps
                    .iter()
                    .enumerate()
                    .map(|(j, step)| {
                        let j = j.to_string();
                        let mut r = rng(&[&seed, "prm", problem, &j, step]);
                        let v = match extract_boxed(step) {
                            None => 0.6 + r.uniform(-0.1, 0.1),
                            Some(b) if answer_key(Some(&b)) == gold => 0.75 + r.uniform(-0.15, 0.15),
                            Some(_) => 0.4 + r.uniform(-0.15, 0.15),
                        };
                        v.clamp(0.0, 1.0)
                    })
                    .collect()
            })
            .collect();
        tokio::task::yield_now().await;
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::data::fixtures::qs;
    use crate::grading::is_correct;
    use crate::prompts::solve_prompt;
    use crate::schema::Sampling;

    pub fn mock() -> MockBackend {
        MockBackend::new(Arc::new(qs()))
    }

    pub fn req(prompt: String, n: usize, stop: Option<Vec<String>>, deltas: bool) -> GenRequest {
        GenRequest { prompt, n, sampling: Sampling::default(), stop, deltas }
    }

    pub async fn collect(s: GenStream) -> Vec<GenEvent> {
        s.map(|e| e.unwrap()).collect().await
    }

    pub fn dones(ev: &[GenEvent]) -> Vec<Done> {
        ev.iter().filter_map(|e| if let GenEvent::Done(d) = e { Some(d.clone()) } else { None }).collect()
    }

    #[tokio::test]
    async fn generate_n_streams_and_one_done_each() {
        let qs = qs();
        let ev = collect(mock().generate(req(solve_prompt(&qs[0].problem), 4, None, true))).await;
        let ds = dones(&ev);
        let mut idx: Vec<usize> = ds.iter().map(|d| d.index).collect();
        idx.sort();
        assert_eq!(idx, vec![0, 1, 2, 3]);
        assert!(ds.iter().all(|d| d.finished && extract_boxed(&d.text).is_some()));
        for d in &ds {
            let joined: String = ev
                .iter()
                .filter_map(|e| match e {
                    GenEvent::Delta { index, text } if *index == d.index => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(joined, d.text);
        }
    }

    #[tokio::test]
    async fn answers_match_the_python_mock() {
        let qs = qs();
        let answers = |qi: usize| {
            let p = solve_prompt(&qs[qi].problem);
            async move {
                dones(&collect(mock().generate(req(p, 8, None, false))).await)
                    .iter()
                    .map(|d| extract_boxed(&d.text).unwrap())
                    .collect::<Vec<_>>()
            }
        };
        let s51 = r"\sqrt{51}";
        assert_eq!(answers(0).await, [s51, s51, s51, "-1", "0", "-1", s51, "-1"]);
        assert_eq!(answers(3).await, ["42", "42", "42", "-1", "7", "-1", "42", "-1"]);
        let e = r"11\sqrt2";
        assert_eq!(answers(7).await, ["7", "-1", e, e, e, "7", "7", "7"]);
    }

    #[tokio::test]
    async fn scores_match_the_python_mock() {
        let qs = qs();
        let good = vec!["Step 1: a.".to_string(), format!("So the answer is \\boxed{{{}}}.", qs[0].answer)];
        let bad = vec!["x".to_string(), r"So \boxed{12345}.".to_string()];
        let s = mock().score(&qs[0].problem, vec![good, bad]).await.unwrap();
        assert_eq!(
            s,
            vec![vec![0.6958604119624656, 0.7697388479288726], vec![0.5361469794658175, 0.25365014565276167]]
        );
    }

    #[tokio::test]
    async fn without_deltas_yields_only_dones() {
        let ev = collect(mock().generate(req(solve_prompt(&qs()[0].problem), 3, None, false))).await;
        assert_eq!(ev.len(), 3);
        assert!(ev.iter().all(|e| matches!(e, GenEvent::Done(_))));
    }

    #[tokio::test]
    async fn easy_questions_mostly_correct_hard_mostly_wrong() {
        let qs = qs();
        let acc = |q: Question| async move {
            let ds = dones(&collect(mock().generate(req(solve_prompt(&q.problem), 64, None, false))).await);
            let gold = answer_key(Some(&q.answer));
            ds.iter().filter(|d| answer_key(extract_boxed(&d.text).as_deref()) == gold).count() as f64 / 64.0
        };
        let easy = qs.iter().find(|q| q.level == 1).unwrap().clone();
        let hard = qs.iter().find(|q| q.level == 5).unwrap().clone();
        assert!(acc(easy).await > 0.6);
        assert!(acc(hard).await < 0.4);
    }

    #[tokio::test]
    async fn stop_yields_one_step_until_final() {
        let mb = mock().with_steps(3);
        let mut prefix = solve_prompt(&qs()[0].problem);
        let (mut finished, mut n) = (false, 0);
        while !finished {
            let d =
                dones(&collect(mb.generate(req(prefix.clone(), 1, Some(vec!["\n\n".into()]), true))).await)[0].clone();
            assert!(!d.text.contains("\n\n"));
            prefix += &format!("{}\n\n", d.text);
            finished = d.finished;
            n += 1;
        }
        assert_eq!(n, 3);
        assert!(extract_boxed(&prefix).is_some());
    }

    #[tokio::test]
    async fn unknown_problem_is_level3_with_gold_42() {
        let ev = collect(mock().generate(req(solve_prompt("A brand new custom problem?"), 8, None, true))).await;
        let answers: Vec<String> = dones(&ev).iter().filter_map(|d| extract_boxed(&d.text)).collect();
        assert_eq!(answers.len(), 8);
        assert!(answers.iter().any(|a| a == "42"));
        let s = mock()
            .score("A brand new custom problem?", vec![vec![r"So \boxed{42}.".into()], vec![r"So \boxed{0}.".into()]])
            .await
            .unwrap();
        assert!(s[0][0] > s[1][0]);
    }

    #[test]
    fn wrong_answers_are_never_graded_correct() {
        let mb = mock();
        for q in qs() {
            for w in mb.wrong_answers(&q) {
                assert!(!is_correct(Some(w), &q.answer), "{} vs {w}", q.answer);
            }
        }
    }
}
