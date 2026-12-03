//! Scaling curves, per-level tables and the cross-validated compute-optimal line.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::Serialize;

use crate::aggregate::answer_key;
use crate::pyrand::PyRandom;
use crate::schema::SampleRecord;

pub const BASELINE: &str = "pass@1";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResultRow {
    pub question_id: String,
    pub method: String,
    pub budget: i64,
    pub accuracy: f64,
    pub tokens: i64,
    pub seconds: f64,
}

impl ResultRow {
    pub fn new(question_id: &str, method: &str, budget: i64, accuracy: f64, tokens: i64, seconds: f64) -> Self {
        ResultRow { question_id: question_id.into(), method: method.into(), budget, accuracy, tokens, seconds }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Aggregate {
    Majority,
    BestOfN,
}

pub fn mean(xs: impl IntoIterator<Item = f64>) -> Option<f64> {
    let (sum, n) = xs.into_iter().fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    (n > 0).then(|| sum / n as f64)
}

/// Python's `round(x)` to an integer: halves go to the even neighbour.
pub fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn aggregate_correct(keys: &[Option<String>], weights: &[f64], correct_keys: &HashSet<&str>, subset: &[usize]) -> bool {
    // Totals in first-seen order, so ties go to the earliest answer, as in the live vote.
    let mut totals: Vec<(&str, f64)> = Vec::new();
    for &i in subset {
        let Some(k) = keys[i].as_deref() else { continue };
        match totals.iter_mut().find(|(key, _)| *key == k) {
            Some((_, t)) => *t += weights[i],
            None => totals.push((k, weights[i])),
        }
    }
    let mut best: Option<(&str, f64)> = None;
    for (k, t) in totals {
        if best.is_none_or(|(_, bt)| t > bt) {
            best = Some((k, t));
        }
    }
    best.is_some_and(|(k, _)| correct_keys.contains(k))
}

/// Expected accuracy of the aggregate over k samples drawn without replacement from the pool.
pub fn subsample_curve(
    samples: &[SampleRecord],
    budgets: &[i64],
    method: Aggregate,
    repeats: usize,
    seed: i64,
) -> Vec<(i64, f64)> {
    let keys: Vec<Option<String>> = samples.iter().map(|s| answer_key(s.answer.as_deref())).collect();
    let weights: Vec<f64> = match method {
        Aggregate::Majority => vec![1.0; samples.len()],
        Aggregate::BestOfN => samples.iter().map(|s| s.prm().unwrap_or(0.0)).collect(),
    };
    let correct_keys: HashSet<&str> =
        keys.iter().zip(samples).filter(|(_, s)| s.correct).filter_map(|(k, _)| k.as_deref()).collect();
    let mut rng = PyRandom::from_i64(seed);
    let n = samples.len();
    let mut out = Vec::new();
    for &k in budgets {
        let acc = if n == 0 {
            0.0
        } else if k as usize >= n {
            let all: Vec<usize> = (0..n).collect();
            f64::from(u8::from(aggregate_correct(&keys, &weights, &correct_keys, &all)))
        } else {
            let mut hits = 0;
            for _ in 0..repeats {
                let mut subset = rng.sample_range(n, k as usize);
                subset.sort_unstable();
                hits += usize::from(aggregate_correct(&keys, &weights, &correct_keys, &subset));
            }
            hits as f64 / repeats as f64
        };
        out.push((k, acc));
    }
    out
}

pub fn pass_at_1(samples: &[SampleRecord]) -> f64 {
    mean(samples.iter().map(|s| f64::from(u8::from(s.correct)))).unwrap_or(0.0)
}

/// Rows for majority and best-of-N at each budget plus the pass@1 baseline. Cost per row is
/// estimated from the pool: mean tokens per sample x k; seconds is the mean sample latency
/// (samples run in parallel, so wall time barely grows with k).
pub fn pool_rows(
    question_id: &str,
    samples: &[SampleRecord],
    budgets: &[i64],
    repeats: usize,
    seed: i64,
) -> Vec<ResultRow> {
    let mean_tokens = mean(samples.iter().map(|s| s.tokens as f64)).unwrap_or(0.0);
    let mean_secs = mean(samples.iter().map(|s| s.seconds)).unwrap_or(0.0);
    let mut rows = vec![ResultRow::new(question_id, BASELINE, 1, pass_at_1(samples), py_round(mean_tokens), mean_secs)];
    for (name, method) in [("majority", Aggregate::Majority), ("bon", Aggregate::BestOfN)] {
        for (k, acc) in subsample_curve(samples, budgets, method, repeats, seed) {
            rows.push(ResultRow::new(question_id, name, k, acc, py_round(mean_tokens * k as f64), mean_secs));
        }
    }
    rows
}

/// Mean accuracy per method and budget.
pub fn curves(rows: &[ResultRow]) -> BTreeMap<String, BTreeMap<i64, f64>> {
    let mut acc: BTreeMap<String, BTreeMap<i64, Vec<f64>>> = BTreeMap::new();
    for r in rows {
        acc.entry(r.method.clone()).or_default().entry(r.budget).or_default().push(r.accuracy);
    }
    acc.into_iter().map(|(m, by_b)| (m, by_b.into_iter().map(|(b, v)| (b, mean(v).unwrap_or(0.0))).collect())).collect()
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LevelRow {
    pub level: i64,
    pub method: String,
    pub budget: i64,
    pub accuracy: f64,
    pub n: usize,
}

pub fn level_table(rows: &[ResultRow], levels: &HashMap<String, i64>) -> Vec<LevelRow> {
    let mut acc: BTreeMap<(i64, String, i64), Vec<f64>> = BTreeMap::new();
    for r in rows {
        if let Some(&lv) = levels.get(&r.question_id) {
            acc.entry((lv, r.method.clone(), r.budget)).or_default().push(r.accuracy);
        }
    }
    acc.into_iter()
        .map(|((level, method, budget), v)| LevelRow {
            level,
            method,
            budget,
            n: v.len(),
            accuracy: mean(v).unwrap_or(0.0),
        })
        .collect()
}

/// Two folds, stratified by level. The alternation continues across levels so the folds stay
/// balanced even with one question per level. Returned in assignment order.
pub fn fold_assignment(levels: &HashMap<String, i64>, seed: i64) -> Vec<(String, usize)> {
    let mut rng = PyRandom::from_i64(seed);
    let distinct: BTreeSet<i64> = levels.values().copied().collect();
    let mut folds = Vec::new();
    let mut i = 0;
    for lv in distinct {
        let mut qids: Vec<&String> = levels.iter().filter(|(_, l)| **l == lv).map(|(q, _)| q).collect();
        qids.sort();
        rng.shuffle(&mut qids);
        for q in qids {
            folds.push((q.clone(), i % 2));
            i += 1;
        }
    }
    folds
}

/// Pick the best method per (level, budget) on one fold, score it on the other, both ways.
/// Folds are drawn over the questions that have results, not the whole dataset.
pub fn compute_optimal(rows: &[ResultRow], levels: &HashMap<String, i64>, seed: i64) -> BTreeMap<i64, f64> {
    let present: HashSet<&str> = rows.iter().map(|r| r.question_id.as_str()).collect();
    let levels: HashMap<String, i64> =
        levels.iter().filter(|(q, _)| present.contains(q.as_str())).map(|(q, l)| (q.clone(), *l)).collect();
    let folds = fold_assignment(&levels, seed);
    // budget -> method -> question -> accuracy
    let mut table: BTreeMap<i64, BTreeMap<&str, HashMap<&str, f64>>> = BTreeMap::new();
    for r in rows {
        if r.method != BASELINE && levels.contains_key(&r.question_id) {
            table.entry(r.budget).or_default().entry(&r.method).or_default().insert(&r.question_id, r.accuracy);
        }
    }
    let distinct: BTreeSet<i64> = levels.values().copied().collect();
    let mut out = BTreeMap::new();
    for (budget, by_method) in &table {
        let mut scores = Vec::new();
        for fold in [0, 1] {
            let train: Vec<&str> = folds.iter().filter(|(_, f)| *f != fold).map(|(q, _)| q.as_str()).collect();
            for &lv in &distinct {
                let test_q: Vec<&str> =
                    folds.iter().filter(|(q, f)| *f == fold && levels[q] == lv).map(|(q, _)| q.as_str()).collect();
                if test_q.is_empty() {
                    continue;
                }
                let train_lv: Vec<&str> = train.iter().copied().filter(|q| levels[*q] == lv).collect();
                let Some(choice) = best(by_method, &train_lv).or_else(|| best(by_method, &train)) else { continue };
                scores.extend(test_q.iter().filter_map(|q| by_method[choice].get(q)));
            }
        }
        if let Some(m) = mean(scores) {
            out.insert(*budget, m);
        }
    }
    out
}

fn best<'a>(by_method: &BTreeMap<&'a str, HashMap<&str, f64>>, qids: &[&str]) -> Option<&'a str> {
    let mut best: Option<(&str, f64)> = None;
    for (m, accs) in by_method {
        if let Some(v) = mean(qids.iter().filter_map(|q| accs.get(q).copied())) {
            if best.is_none_or(|(_, b)| v > b) {
                best = Some((m, v));
            }
        }
    }
    best.map(|(m, _)| m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(ans: Option<&str>, ok: bool, prm: f64, tokens: i64) -> SampleRecord {
        SampleRecord {
            idx: 0,
            text: String::new(),
            answer: ans.map(String::from),
            correct: ok,
            prm_steps: Some(vec![prm]),
            tokens,
            seconds: 0.1,
        }
    }

    fn at(curve: &[(i64, f64)], k: i64) -> f64 {
        curve.iter().find(|(b, _)| *b == k).unwrap().1
    }

    fn lv(pairs: &[(&str, i64)]) -> HashMap<String, i64> {
        pairs.iter().map(|(q, l)| (q.to_string(), *l)).collect()
    }

    #[test]
    fn subsample_full_pool_exact() {
        let pool = [s(Some("3"), true, 0.5, 10), s(Some("3"), true, 0.5, 10), s(Some("5"), false, 0.5, 10)];
        assert_eq!(at(&subsample_curve(&pool, &[3], Aggregate::Majority, 100, 0), 3), 1.0);
    }

    #[test]
    fn subsample_k1_equals_pass1() {
        let pool = [
            s(Some("3"), true, 0.5, 10),
            s(Some("5"), false, 0.5, 10),
            s(Some("5"), false, 0.5, 10),
            s(Some("7"), false, 0.5, 10),
        ];
        assert!((at(&subsample_curve(&pool, &[1], Aggregate::Majority, 4000, 0), 1) - 0.25).abs() < 0.03);
        assert_eq!(pass_at_1(&pool), 0.25);
    }

    #[test]
    fn bon_prefers_high_prm() {
        let pool = [s(Some("3"), true, 0.9, 10), s(Some("5"), false, 0.2, 10), s(Some("5"), false, 0.2, 10)];
        assert_eq!(at(&subsample_curve(&pool, &[3], Aggregate::BestOfN, 100, 0), 3), 1.0);
        assert_eq!(at(&subsample_curve(&pool, &[3], Aggregate::Majority, 100, 0), 3), 0.0);
    }

    #[test]
    fn no_answer_samples_never_win() {
        let pool = [s(None, false, 0.5, 10), s(None, false, 0.5, 10), s(Some("3"), true, 0.5, 10)];
        assert_eq!(at(&subsample_curve(&pool, &[3], Aggregate::Majority, 100, 0), 3), 1.0);
        assert_eq!(at(&subsample_curve(&[s(None, false, 0.5, 10)], &[1], Aggregate::Majority, 100, 0), 1), 0.0);
    }

    fn ten() -> Vec<SampleRecord> {
        (0..10).map(|i| s(Some(&(i % 3).to_string()), i % 3 == 0, 0.1 * i as f64, 10 + i)).collect()
    }

    #[test]
    fn subsample_matches_python() {
        // Values from the Python app's subsample_curve on the same pools and seeds.
        let b = [1, 2, 4, 8, 10];
        assert_eq!(
            subsample_curve(&ten(), &b, Aggregate::BestOfN, 50, 1),
            vec![(1, 0.48), (2, 0.32), (4, 0.42), (8, 0.6), (10, 1.0)]
        );
        assert_eq!(
            subsample_curve(&ten(), &b, Aggregate::Majority, 50, 3),
            vec![(1, 0.46), (2, 0.46), (4, 0.56), (8, 0.72), (10, 1.0)]
        );
        let big: Vec<SampleRecord> =
            (0..64).map(|i| s(Some(&(i % 7).to_string()), i % 7 == 2, (i * 37 % 11) as f64 / 10.0, 5)).collect();
        assert_eq!(
            subsample_curve(&big, &[1, 2, 4, 8, 16, 32, 64], Aggregate::BestOfN, 100, 0),
            vec![(1, 0.12), (2, 0.18), (4, 0.16), (8, 0.12), (16, 0.17), (32, 0.17), (64, 0.0)]
        );
    }

    #[test]
    fn pool_rows_shape() {
        let pool = [s(Some("3"), true, 0.5, 10), s(Some("5"), false, 0.5, 21)];
        let rows = pool_rows("q", &pool, &[1, 2], 10, 0);
        let got: Vec<(&str, i64, f64, i64)> =
            rows.iter().map(|r| (r.method.as_str(), r.budget, r.accuracy, r.tokens)).collect();
        // Python: mean 15.5 tokens rounds half-to-even to 16; 31.0 for k=2.
        assert_eq!(
            got,
            vec![
                ("pass@1", 1, 0.5, 16),
                ("majority", 1, 0.2, 16),
                ("majority", 2, 1.0, 31),
                ("bon", 1, 0.2, 16),
                ("bon", 2, 1.0, 31)
            ]
        );
    }

    #[test]
    fn compute_optimal_picks_per_level_best() {
        let levels = lv(&[("a0", 1), ("a1", 1), ("a2", 1), ("a3", 1), ("b0", 2), ("b1", 2), ("b2", 2), ("b3", 2)]);
        let mut rows = vec![];
        for q in levels.keys() {
            let a = q.starts_with('a');
            rows.push(ResultRow::new(q, "majority", 4, if a { 1.0 } else { 0.0 }, 0, 0.0));
            rows.push(ResultRow::new(q, "bon", 4, if a { 0.0 } else { 1.0 }, 0, 0.0));
        }
        assert_eq!(compute_optimal(&rows, &levels, 0)[&4], 1.0);
        assert_eq!(curves(&rows)["majority"][&4], 0.5);
    }

    #[test]
    fn compute_optimal_uses_held_out_fold() {
        let levels = lv(&[("q0", 1), ("q1", 1), ("q2", 1), ("q3", 1)]);
        let folds: HashMap<String, usize> = fold_assignment(&levels, 0).into_iter().collect();
        let mut fs: Vec<usize> = folds.values().copied().collect();
        fs.sort();
        assert_eq!(fs, vec![0, 0, 1, 1]);
        let mut rows = vec![];
        for q in levels.keys() {
            rows.push(ResultRow::new(q, "majority", 4, f64::from(u8::from(folds[q] == 0)), 0, 0.0));
            rows.push(ResultRow::new(q, "bon", 4, f64::from(u8::from(folds[q] == 1)), 0, 0.0));
        }
        assert!(compute_optimal(&rows, &levels, 0)[&4] < 1.0);
    }

    #[test]
    fn folds_and_compute_optimal_match_python() {
        let levels: HashMap<String, i64> = (0..23).map(|i| (format!("q{i}"), i % 5 + 1)).collect();
        let mut folds = fold_assignment(&levels, 4);
        folds.sort();
        let ones: Vec<&str> = folds.iter().filter(|(_, f)| *f == 1).map(|(q, _)| q.as_str()).collect();
        assert_eq!(ones, ["q1", "q14", "q15", "q17", "q19", "q21", "q22", "q3", "q5", "q6", "q8"]);
        let mut rows = vec![];
        for q in levels.keys() {
            let n: i64 = q[1..].parse().unwrap();
            for m in ["majority", "bon", "beam"] {
                for b in [4, 16] {
                    rows.push(ResultRow::new(q, m, b, ((n * (b + m.len() as i64)) % 3) as f64 / 2.0, 0, 0.0));
                }
            }
        }
        let co = compute_optimal(&rows, &levels, 4);
        assert!((co[&4] - 0.4782608695652174).abs() < 1e-12);
        assert!((co[&16] - 0.4782608695652174).abs() < 1e-12);
    }

    #[test]
    fn level_table_means() {
        let levels = lv(&[("a", 1), ("b", 1), ("c", 2)]);
        let rows = [
            ResultRow::new("a", "bon", 4, 1.0, 0, 0.0),
            ResultRow::new("b", "bon", 4, 0.0, 0, 0.0),
            ResultRow::new("c", "bon", 4, 1.0, 0, 0.0),
        ];
        let t = level_table(&rows, &levels);
        assert!(t.contains(&LevelRow { level: 1, method: "bon".into(), budget: 4, accuracy: 0.5, n: 2 }));
        assert!(t.contains(&LevelRow { level: 2, method: "bon".into(), budget: 4, accuracy: 1.0, n: 1 }));
    }

    #[test]
    fn folds_balanced_with_one_question_per_level() {
        let levels: HashMap<String, i64> = (0..5).map(|i| (format!("q{i}"), i + 1)).collect();
        let zeros = fold_assignment(&levels, 0).iter().filter(|(_, f)| *f == 0).count();
        assert!(zeros == 2 || zeros == 3);
        let rows: Vec<ResultRow> = levels.keys().map(|q| ResultRow::new(q, "bon", 4, 1.0, 0, 0.0)).collect();
        assert_eq!(compute_optimal(&rows, &levels, 0)[&4], 1.0);
    }

    #[test]
    fn compute_optimal_ignores_questions_without_rows() {
        let levels: HashMap<String, i64> = (0..20).map(|i| (format!("q{i}"), i % 5 + 1)).collect();
        // Benchmark only dataset-wide fold-0 questions: dataset-wide folds would leave nothing to train on.
        let bench: Vec<String> =
            fold_assignment(&levels, 0).into_iter().filter(|(_, f)| *f == 0).map(|(q, _)| q).collect();
        let rows: Vec<ResultRow> = bench.iter().map(|q| ResultRow::new(q, "bon", 4, 1.0, 0, 0.0)).collect();
        assert_eq!(compute_optimal(&rows, &levels, 0)[&4], 1.0);
    }
}
