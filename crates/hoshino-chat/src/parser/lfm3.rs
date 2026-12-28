//! LFM3 ChatML parser.
//!
//! The template prefills ` thinking` with no trailing newline and emits
//! content straight after `</think>`, so newlines inside both spans are kept.

use super::ResponseParser;
use super::tags::{ParseConfig, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct Lfm3Parser {
    inner: TagParser,
}

impl Lfm3Parser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        Self {
            inner: TagParser::new(ParseConfig::lfm(thinking, prompt_opens), stops),
        }
    }
}

impl ResponseParser for Lfm3Parser {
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
