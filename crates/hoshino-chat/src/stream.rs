//! Shared output types and UTF-8 decoding helper for streaming parsers.

/// One streamed piece of a response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

/// Parsed pieces accumulated from a turn's deltas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<(String, String)>,
}

impl ChatOutput {
    pub(crate) fn apply(&mut self, delta: &Delta) {
        match delta {
            Delta::Reasoning(r) => self.reasoning.push_str(r),
            Delta::Content(c) => self.content.push_str(c),
            Delta::ToolCall { name, arguments } => {
                self.tool_calls.push((name.clone(), arguments.clone()))
            }
        }
    }
}

/// Newly decoded text to feed after `prev`. Byte-level tokenizers replace an
/// incomplete multi-byte sequence with U+FFFD until the remaining byte tokens
/// arrive, so a trailing replacement character is held back (unless
/// `final_flush`) to keep `prev` a prefix of the next decode.
pub fn decoded_suffix<'a>(prev: &str, raw: &'a str, final_flush: bool) -> &'a str {
    let stable = if final_flush {
        raw
    } else {
        raw.trim_end_matches('\u{FFFD}')
    };
    stable.strip_prefix(prev).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_incomplete_utf8_tail() {
        assert_eq!(decoded_suffix("hi", "hi\u{FFFD}", false), "");
        assert_eq!(decoded_suffix("hi", "hi😊", false), "😊");
        assert_eq!(decoded_suffix("hi", "hi\u{FFFD}", true), "\u{FFFD}");
        assert_eq!(decoded_suffix("hi😊", "hi😊!", false), "!");
    }
}
