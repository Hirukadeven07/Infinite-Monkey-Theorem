//! Model backends. Every backend streams samples and scores solutions with a PRM.

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde_json::Value;

use crate::schema::{GenEvent, Result, Sampling};

/// One generation request: `n` samples of `prompt`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenRequest {
    pub prompt: String,
    pub n: usize,
    pub sampling: Sampling,
    /// Stop strings; `Some(["\n\n"])` asks for one reasoning step at a time.
    pub stop: Option<Vec<String>>,
    /// Whether to stream token deltas, or only send finished samples.
    pub deltas: bool,
}

pub type GenStream = BoxStream<'static, Result<GenEvent>>;

#[async_trait]
pub trait Backend: Send + Sync {
    /// "colab" or "mock".
    fn kind(&self) -> &'static str;

    /// policy_model, policy_dtype, prm_model, prm_precision, gpu, vllm_version, mock.
    fn info(&self) -> Value;

    /// Interleaved deltas and exactly one `Done` per index 0..n (only `Done`s without deltas).
    /// Dropping the stream early cancels the job.
    fn generate(&self, req: GenRequest) -> GenStream;

    /// Per-step PRM scores in [0, 1] for each solution (a list of steps).
    async fn score(&self, problem: &str, solutions: Vec<Vec<String>>) -> Result<Vec<Vec<f64>>>;

    /// Whether the backend is reachable right now.
    fn connected(&self) -> bool {
        true
    }

    /// Re-open a dropped connection if possible; true if connected afterwards.
    async fn ensure_connected(&self) -> bool {
        true
    }

    async fn close(&self) {}

    /// Whether this is the fake model (results are labelled as such).
    fn is_mock(&self) -> bool {
        self.info().get("mock").and_then(Value::as_bool).unwrap_or(false)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::mock::tests::mock;
    use crate::mock::MockBackend;

    /// The mock model, recording how it was called.
    pub struct Spy {
        inner: MockBackend,
        calls: Mutex<Vec<GenRequest>>,
        scores: Mutex<usize>,
    }

    impl Spy {
        pub fn new() -> Self {
            Spy { inner: mock(), calls: Mutex::new(vec![]), scores: Mutex::new(0) }
        }

        pub fn requests(&self) -> Vec<GenRequest> {
            self.calls.lock().unwrap().clone()
        }

        pub fn prompts(&self) -> Vec<String> {
            self.calls.lock().unwrap().iter().map(|r| r.prompt.clone()).collect()
        }

        pub fn deltas_flags(&self) -> Vec<bool> {
            self.calls.lock().unwrap().iter().map(|r| r.deltas).collect()
        }

        /// Generations without a stop string (whole solutions rather than beam steps).
        pub fn plain_calls(&self) -> usize {
            self.calls.lock().unwrap().iter().filter(|r| r.stop.is_none()).count()
        }

        pub fn score_calls(&self) -> usize {
            *self.scores.lock().unwrap()
        }
    }

    #[async_trait]
    impl Backend for Spy {
        fn kind(&self) -> &'static str {
            "mock"
        }

        fn info(&self) -> Value {
            self.inner.info()
        }

        fn generate(&self, req: GenRequest) -> GenStream {
            self.calls.lock().unwrap().push(req.clone());
            self.inner.generate(req)
        }

        async fn score(&self, problem: &str, solutions: Vec<Vec<String>>) -> Result<Vec<Vec<f64>>> {
            *self.scores.lock().unwrap() += 1;
            self.inner.score(problem, solutions).await
        }
    }
}
