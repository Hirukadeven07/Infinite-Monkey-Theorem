//! Raw Qwen3 (non-thinking) prompts. Built as strings so the local app needs no tokenizer.

pub const PROMPT_VERSION: &str = "v1";

pub const INSTRUCTION: &str = "Solve the following math problem step by step. Separate steps with a blank line. \
Put the final answer in \\boxed{}.";

/// How many previous attempts a revision prompt shows.
pub const REVISION_WINDOW: usize = 4;

fn template(content: &str) -> String {
    format!("<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

pub fn solve_prompt(problem: &str) -> String {
    template(&format!("{INSTRUCTION}\n\n{problem}"))
}

pub fn revision_prompt(problem: &str, previous: &[String]) -> String {
    let start = previous.len().saturating_sub(REVISION_WINDOW);
    let mut parts = vec![INSTRUCTION.to_string(), problem.to_string()];
    for (i, text) in previous[start..].iter().enumerate() {
        parts.push(format!("Previous attempt {}:\n{text}", start + i + 1));
    }
    parts.push("Check the previous attempts for mistakes and write a corrected, complete solution.".into());
    template(&parts.join("\n\n"))
}

/// Steps are separated by blank lines; empty steps are dropped.
pub fn split_steps(text: &str) -> Vec<String> {
    text.split("\n\n").map(py_strip).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

/// Python's `str.strip()` (Unicode whitespace).
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(char::is_whitespace)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_prompt_is_qwen3_non_thinking() {
        let p = solve_prompt("What is 1+1?");
        assert!(p.starts_with("<|im_start|>user\nSolve the following math problem step by step."));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(p.contains("What is 1+1?"));
    }

    #[test]
    fn revision_prompt_keeps_last_four() {
        let prev: Vec<String> = (0..6).map(|i| format!("att{i}")).collect();
        let p = revision_prompt("Q", &prev);
        assert!(!p.contains("att0") && !p.contains("att1") && p.contains("att2") && p.contains("att5"));
        assert!(p.contains("Previous attempt 3:\natt2"));
    }

    #[test]
    fn split_steps_drops_empty() {
        assert_eq!(split_steps("a\n\nb\n\n\n\nc\n\n"), vec!["a", "b", "c"]);
    }
}
