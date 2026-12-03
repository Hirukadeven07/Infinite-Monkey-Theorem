//! MATH-500 loading and stratified subsets.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Deserialize;

use crate::pyrand::PyRandom;
use crate::schema::Question;

pub const MATH500_URL: &str = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl";
pub const DEFAULT_PATH: &str = "data/math500.jsonl";

#[derive(Deserialize)]
struct Row {
    unique_id: String,
    problem: String,
    answer: String,
    level: serde_json::Value,
    subject: String,
}

/// Parse MATH-500 JSON lines; blank lines are skipped.
pub fn parse_math500(text: &str) -> Result<Vec<Question>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: Row = serde_json::from_str(line).map_err(|e| format!("line {}: {e}", n + 1))?;
        let level = match &row.level {
            serde_json::Value::Number(x) => x.as_i64(),
            serde_json::Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }
        .ok_or_else(|| format!("line {}: bad level {}", n + 1, row.level))?;
        out.push(Question { id: row.unique_id, problem: row.problem, answer: row.answer, level, subject: row.subject });
    }
    Ok(out)
}

/// Load MATH-500 from `path`, which must already exist (see [`download_math500`]).
pub fn read_math500(path: &Path) -> Result<Vec<Question>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_math500(&text)
}

/// `per_level` questions from each difficulty level, chosen by a seeded shuffle. Same seed,
/// same questions as the Python version of the app.
pub fn stratified_subset(questions: &[Question], per_level: usize, seed: i64) -> Vec<Question> {
    let mut rng = PyRandom::from_i64(seed);
    let levels: BTreeSet<i64> = questions.iter().map(|q| q.level).collect();
    let mut out = Vec::new();
    for level in levels {
        let mut pool: Vec<&Question> = questions.iter().filter(|q| q.level == level).collect();
        pool.sort_by(|a, b| a.id.cmp(&b.id));
        rng.shuffle(&mut pool);
        out.extend(pool.into_iter().take(per_level).cloned());
    }
    out
}

#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    pub const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/math500_sample.jsonl");

    pub fn qs() -> Vec<Question> {
        read_math500(Path::new(FIXTURE)).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::qs;
    use super::*;

    #[test]
    fn load_math500_from_fixture() {
        let qs = qs();
        assert_eq!(qs.len(), 10);
        assert_eq!(qs.iter().map(|q| q.level).collect::<BTreeSet<_>>(), (1..=5).collect());
        assert!(qs.iter().all(|q| !q.id.is_empty() && !q.answer.is_empty()));
    }

    #[test]
    fn stratified_subset_deterministic() {
        let qs = qs();
        let a = stratified_subset(&qs, 1, 0);
        let b = stratified_subset(&qs, 1, 0);
        assert_eq!(a, b);
        let mut levels: Vec<i64> = a.iter().map(|q| q.level).collect();
        levels.sort();
        assert_eq!(levels, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn stratified_subset_picks_the_same_questions_as_python() {
        let ids = |seed| stratified_subset(&qs(), 1, seed).into_iter().map(|q| q.id).collect::<Vec<_>>();
        assert_eq!(
            ids(0),
            [
                "test/intermediate_algebra/134.json",
                "test/prealgebra/1622.json",
                "test/number_theory/572.json",
                "test/prealgebra/1302.json",
                "test/intermediate_algebra/1197.json",
            ]
        );
        assert_eq!(
            ids(7),
            [
                "test/intermediate_algebra/134.json",
                "test/precalculus/807.json",
                "test/algebra/2584.json",
                "test/precalculus/927.json",
                "test/intermediate_algebra/1994.json",
            ]
        );
    }
}
