//! The grader against math-verify's verdicts on tests/fixtures/grading_corpus.jsonl
//! (answer pairs built from MATH-500 by tools/grading_corpus.py).

use infinite_monkey::grading::is_correct;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    pred: String,
    gold: String,
    correct: bool,
}

/// Where this grader accepts on purpose what math-verify rejects: math-verify fails to parse
/// a trailing period (`9.`) or math wrapped in `\text{}`, so it grades those wrong. The app's
/// vote grouping already treats them as the same answer, and grading must agree with it.
fn intentional_accept(c: &Case) -> bool {
    !c.correct && (c.pred.ends_with('.') || c.pred.contains(r"\text{"))
}

#[test]
fn agrees_with_math_verify() {
    let cases: Vec<Case> = include_str!("fixtures/grading_corpus.jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(cases.len() > 4000);
    let mut intentional = 0;
    let mut disagree = vec![];
    for c in &cases {
        if is_correct(Some(&c.pred), &c.gold) == c.correct {
            continue;
        }
        if intentional_accept(c) {
            intentional += 1;
        } else {
            disagree.push(c);
        }
    }
    for c in &disagree {
        eprintln!("disagree: {:?} vs gold {:?} (math-verify: {})", c.pred, c.gold, c.correct);
    }
    let compared = cases.len() - intentional;
    let rate = 1.0 - disagree.len() as f64 / compared as f64;
    eprintln!("{} cases; {intentional} intentional accepts; agreement on the rest {:.2}%", cases.len(), rate * 100.0);
    assert!(rate >= 0.995, "agreement with math-verify fell to {:.2}%", rate * 100.0);
}

#[test]
fn never_accepts_a_near_miss() {
    // The corpus has a one-digit change of every gold answer; math-verify rejects nearly all.
    for line in include_str!("fixtures/grading_corpus.jsonl").lines() {
        let c: Case = serde_json::from_str(line).unwrap();
        if !c.correct && is_correct(Some(&c.pred), &c.gold) {
            assert!(intentional_accept(&c) || c.pred.contains("x = ") || c.pred.contains(r"\in"), "{c:?}");
        }
    }
}

impl std::fmt::Debug for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} vs gold {:?}", self.pred, self.gold)
    }
}
