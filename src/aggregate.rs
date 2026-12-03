//! Grouping equivalent answers and voting over them.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

use crate::schema::round_to;

pub const NO_ANSWER: &str = "(no answer)";

static TEXT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}").unwrap());
static SPACE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
const DROP: [&str; 8] = [r"\left", r"\right", r"\!", r"\,", r"\;", r"\:", r"\displaystyle", "$"];

/// Canonical string used to group answers that are written differently.
pub fn answer_key(ans: Option<&str>) -> Option<String> {
    let mut s = ans?.to_string();
    for _ in 0..3 {
        s = TEXT_RE.replace_all(&s, "$1").into_owned();
    }
    for tok in DROP {
        s = s.replace(tok, "");
    }
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac");
    s = s.replace(r"^{\circ}", "").replace(r"^\circ", "");
    s = SPACE_RE.replace_all(&s, "").into_owned();
    let s = s.trim_end_matches('.');
    (!s.is_empty()).then(|| s.to_string())
}

struct Group<'a> {
    key: Option<String>,
    answer: Option<&'a str>,
    votes: usize,
    weight: f64,
    members: Vec<usize>,
    first: usize,
}

/// Groups in order of first occurrence.
fn groups<'a>(answers: &[Option<&'a str>], weights: &[f64]) -> Vec<Group<'a>> {
    let mut out: Vec<Group> = Vec::new();
    let mut index: HashMap<Option<String>, usize> = HashMap::new();
    for (i, (ans, w)) in answers.iter().zip(weights).enumerate() {
        let key = answer_key(*ans);
        let gi = *index.entry(key.clone()).or_insert_with(|| {
            out.push(Group { key, answer: *ans, votes: 0, weight: 0.0, members: vec![], first: i });
            out.len() - 1
        });
        let g = &mut out[gi];
        g.votes += 1;
        g.weight += w;
        g.members.push(i);
    }
    out
}

fn winner<'a>(answers: &[Option<&'a str>], weights: &[f64]) -> Option<&'a str> {
    let mut best: Option<&Group> = None;
    let gs = groups(answers, weights);
    for g in gs.iter().filter(|g| g.key.is_some()) {
        // Highest weight wins; ties go to the earliest group (groups are in first-seen order).
        if best.is_none_or(|b| g.weight > b.weight) {
            best = Some(g);
        }
    }
    best.and_then(|g| g.answer)
}

pub fn majority<'a>(answers: &[Option<&'a str>]) -> Option<&'a str> {
    winner(answers, &vec![1.0; answers.len()])
}

pub fn weighted_vote<'a>(answers: &[Option<&'a str>], scores: &[Option<f64>]) -> Option<&'a str> {
    let weights: Vec<f64> = scores.iter().map(|s| s.unwrap_or(0.0)).collect();
    winner(answers, &weights)
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TallyEntry {
    pub answer: String,
    pub votes: usize,
    pub weight: f64,
    pub correct: bool,
}

/// One entry per group of equivalent answers, strongest first, "no answer" last.
pub fn tally(answers: &[Option<&str>], scores: Option<&[Option<f64>]>, correct: &[bool]) -> Vec<TallyEntry> {
    let weights: Vec<f64> = match scores {
        None => vec![1.0; answers.len()],
        Some(s) => s.iter().map(|x| x.unwrap_or(0.0)).collect(),
    };
    let mut gs = groups(answers, &weights);
    gs.sort_by(|a, b| {
        (a.key.is_none(), b.weight, a.first)
            .partial_cmp(&(b.key.is_none(), a.weight, b.first))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    gs.into_iter()
        .map(|g| TallyEntry {
            answer: match (&g.key, g.answer) {
                (Some(_), Some(a)) => a.to_string(),
                _ => NO_ANSWER.to_string(),
            },
            votes: g.votes,
            weight: round_to(g.weight, 6),
            correct: g.key.is_some() && g.members.iter().any(|&i| correct[i]),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(s: &str) -> Option<String> {
        answer_key(Some(s))
    }

    #[test]
    fn answer_key_normalizes_forms() {
        assert_eq!(k(r"\dfrac{1}{2}"), k(r"\frac{1}{2}"));
        assert_eq!(k(r"\left( 3, \frac{\pi}{2} \right)"), k(r"(3,\frac{\pi}{2})"));
        assert_eq!(k(r"90^\circ"), k("90"));
        assert_eq!(k(r"\text{(B)}"), k("(B)"));
        assert_eq!(answer_key(None), None);
    }

    #[test]
    fn majority_groups_equivalent_forms() {
        assert_eq!(majority(&[Some(r"\frac{1}{2}"), Some("3"), Some(r"\dfrac{1}{2}")]), Some(r"\frac{1}{2}"));
    }

    #[test]
    fn majority_tie_earliest_wins() {
        assert_eq!(majority(&[Some("3"), Some("5")]), Some("3"));
    }

    #[test]
    fn none_never_beats_real_answer() {
        assert_eq!(majority(&[None, None, Some("3")]), Some("3"));
        assert_eq!(weighted_vote(&[None, None, Some("3")], &[Some(0.9), Some(0.9), Some(0.1)]), Some("3"));
        assert_eq!(majority(&[None, None]), None);
        assert_eq!(majority(&[]), None);
    }

    #[test]
    fn weighted_vote_sums_scores() {
        let a = [Some("3"), Some("3"), Some("5")];
        assert_eq!(weighted_vote(&a, &[Some(0.2), Some(0.2), Some(0.9)]), Some("5"));
        assert_eq!(weighted_vote(&a, &[Some(0.5), Some(0.5), Some(0.9)]), Some("3"));
    }

    #[test]
    fn tally_shape() {
        let t = tally(&[Some("3"), None, Some("3")], None, &[true, false, true]);
        assert_eq!(t[0], TallyEntry { answer: "3".into(), votes: 2, weight: 2.0, correct: true });
        assert_eq!(t[1].answer, NO_ANSWER);
        assert!(!t[1].correct);
    }

    #[test]
    fn tally_weighted_order() {
        let t =
            tally(&[Some("3"), Some("5"), Some("5")], Some(&[Some(0.9), Some(0.1), Some(0.1)]), &[true, false, false]);
        assert_eq!(t.iter().map(|e| e.answer.as_str()).collect::<Vec<_>>(), vec!["3", "5"]);
        assert_eq!(t[0].weight, 0.9);
        assert_eq!(t[1].votes, 2);
    }

    #[test]
    fn empty_answer_never_wins() {
        assert_eq!(majority(&[Some(""), Some(""), Some("3")]), Some("3"));
        assert_eq!(k("  "), None);
    }
}
