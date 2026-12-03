//! Answer extraction and equivalence checking.
//!
//! The Python version of the app graded with math-verify (sympy). This is a self-contained
//! replacement: no sympy, no process pool, and no timeouts needed, since every check runs in
//! bounded time. tests/grading_corpus.rs keeps its verdicts in line with math-verify's.

mod equiv;
mod latex;
mod num;

use std::sync::LazyLock;

use regex::Regex;

use crate::prompts::py_strip;

static BOX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\(?:boxed|fbox)\s*\{").unwrap());

/// The content of the last `\boxed{...}` / `\fbox{...}` with balanced braces.
pub fn extract_boxed(text: &str) -> Option<String> {
    let starts: Vec<usize> = BOX_RE.find_iter(text).map(|m| m.end()).collect();
    let bytes = text.as_bytes();
    for &start in starts.iter().rev() {
        let mut depth = 1;
        for (i, &ch) in bytes.iter().enumerate().skip(start) {
            match ch {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        let inner = py_strip(&text[start..i]);
                        return (!inner.is_empty()).then(|| inner.to_string());
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Whether `pred` is a correct answer for `gold`. Missing or blank predictions are wrong.
pub fn is_correct(pred: Option<&str>, gold: &str) -> bool {
    match pred {
        Some(p) if !p.trim().is_empty() => equiv::equivalent(p, gold),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_last_boxed_nested() {
        assert_eq!(extract_boxed(r"x \boxed{1} then \boxed{\frac{1}{2}}").as_deref(), Some(r"\frac{1}{2}"));
    }

    #[test]
    fn extract_fbox() {
        assert_eq!(extract_boxed(r"so \fbox{7}.").as_deref(), Some("7"));
    }

    #[test]
    fn extract_none() {
        assert_eq!(extract_boxed("no answer here"), None);
    }

    #[test]
    fn extract_unbalanced_is_none() {
        assert_eq!(extract_boxed(r"\boxed{\frac{1}{2}"), None);
    }

    #[test]
    fn empty_boxed_is_no_answer() {
        assert_eq!(extract_boxed(r"so \boxed{ }"), None);
    }

    #[test]
    fn equivalent_forms() {
        for (pred, gold) in [
            (r"\frac12", r"\frac{1}{2}"),
            ("0.5", r"\frac{1}{2}"),
            (r"\dfrac{3}{4}", r"\frac{3}{4}"),
            ("(1,2)", "(1, 2)"),
            (r"2\sqrt{2}", r"\sqrt{8}"),
            (r"\left( 3, \frac{\pi}{2} \right)", r"\left( 3, \frac{\pi}{2} \right)"),
        ] {
            assert!(is_correct(Some(pred), gold), "{pred} vs {gold}");
        }
    }

    #[test]
    fn not_equivalent() {
        assert!(!is_correct(Some("3"), "4"));
    }

    #[test]
    fn none_and_garbage_are_wrong() {
        assert!(!is_correct(None, "4"));
        assert!(!is_correct(Some("4"), r"\frac{{{"));
    }

    #[test]
    fn pathological_answers_are_fast_and_wrong() {
        let t = std::time::Instant::now();
        assert!(!is_correct(Some(r"10^{10^{10}}"), "5"));
        assert!(!is_correct(Some(&"(".repeat(5000)), "5"));
        assert!(t.elapsed().as_millis() < 500);
    }
}
