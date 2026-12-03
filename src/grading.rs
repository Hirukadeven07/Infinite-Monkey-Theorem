//! Answer extraction and equivalence checking.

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
}
