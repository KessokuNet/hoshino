//! DeepSeek V3.2 / V4 parser: `<think>` reasoning, DSML tool calls.
//!
//! Reasoning closes at `</think>` or a tool-call start; tool calls use the
//! `<function-name>` form with `<parameter name="...">value</parameter>`.

use super::ResponseParser;
use super::tags::{ParseConfig, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct DeepSeekParser {
    inner: TagParser,
}

impl DeepSeekParser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        Self {
            inner: TagParser::new(
                ParseConfig {
                    think_open: thinking.then_some(tags_think_open()),
                    think_close: "</think>",
                    start_in_think: thinking && prompt_opens,
                    trim_think: true,
                    trim_content_start: true,
                    tool_tags: &[("<tool_call>", "</tool_call>")],
                    parse_tool_calls: true,
                },
                stops,
            ),
        }
    }
}

fn tags_think_open() -> &'static str {
    "<think>"
}

impl ResponseParser for DeepSeekParser {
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
