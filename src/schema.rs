//! Shared data types used across the local app.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub id: String,
    pub problem: String,
    pub answer: String,
    pub level: i64,
    pub subject: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub max_tokens: i64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, top_p: 0.8, top_k: 20, max_tokens: 2048 }
    }
}

/// One event of a streamed generation.
#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    /// A chunk of streamed text for one sample.
    Delta { index: usize, text: String },
    /// A finished sample. `finished == false` means it stopped at a stop string (a step
    /// boundary); `true` means EOS or the length limit.
    Done(Done),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub index: usize,
    pub text: String,
    pub tokens: i64,
    pub finished: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SampleRecord {
    pub idx: usize,
    pub text: String,
    pub answer: Option<String>,
    pub correct: bool,
    pub prm_steps: Option<Vec<f64>>,
    pub tokens: i64,
    pub seconds: f64,
}

impl SampleRecord {
    /// The PRM score of the last step, which stands for the whole solution.
    pub fn prm(&self) -> Option<f64> {
        self.prm_steps.as_ref().and_then(|s| s.last().copied())
    }
}

#[derive(Debug, Clone)]
pub struct MethodResult {
    pub method: String,
    pub budget: usize,
    pub final_answer: Option<String>,
    pub correct: bool,
    pub majority_answer: Option<String>,
    pub tokens: i64,
    pub seconds: f64,
    pub samples: Vec<SampleRecord>,
    pub detail: Value,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The model backend failed or disconnected. Recoverable: resume later.
    #[error("{0}")]
    Backend(String),
    /// One request failed on the backend (e.g. prompt too long) while the connection is fine.
    /// Deterministic, so retrying the same item will fail again.
    #[error("{0}")]
    Job(String),
    /// The request itself is invalid (unknown question, bad budget...).
    #[error("{0}")]
    Invalid(String),
    /// Anything else: a bug.
    #[error("{0}")]
    Internal(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Round like Python's `round(x, digits)`: to the nearest representable decimal, ties to even
/// on the exact binary value.
pub fn round_to(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().unwrap_or(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_to_matches_python() {
        assert_eq!(round_to(2.675, 2), 2.67); // 2.675 is really 2.67499999...
        assert_eq!(round_to(0.1234565, 6), 0.123456); // as Python: the binary value is just below
        assert_eq!(round_to(0.0000005, 6), 0.0);
        assert_eq!(round_to(1.0, 3), 1.0);
    }

    #[test]
    fn prm_is_last_step() {
        let s = SampleRecord {
            idx: 0,
            text: String::new(),
            answer: None,
            correct: false,
            prm_steps: Some(vec![0.1, 0.9]),
            tokens: 0,
            seconds: 0.0,
        };
        assert_eq!(s.prm(), Some(0.9));
    }
}
