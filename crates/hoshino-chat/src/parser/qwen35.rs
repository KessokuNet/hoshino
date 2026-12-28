//! Qwen3.5 / Dory2 / Qwen4exp ChatML parser.
//!
//! Their templates prefill ` thinking\n` when thinking is enabled, close with
//! `</think>`, drop the newlines around the close marker, and emit tool calls
//! as `<tool_call><function=...><parameter=...>`.

use super::ResponseParser;
use super::tags::{ParseConfig, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct Qwen35Parser {
    inner: TagParser,
}

impl Qwen35Parser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        Self {
            inner: TagParser::new(ParseConfig::chatml(thinking, prompt_opens), stops),
        }
    }
}

impl ResponseParser for Qwen35Parser {
    fn push(&mut self, piece: &str, on_delta: &mut dyn FnMut(Delta)) {
        self.inner.push(piece, on_delta);
    }

    fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        self.inner.finish(on_delta);
    }

    fn raw(&self) -> &str {
        self.inner.raw()
    }

    fn output(&self) -> &ChatOutput {
        self.inner.output()
    }
}
