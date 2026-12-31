use super::ResponseParser;
use super::tags::{ParseConfig, TOOL_TAGS_HERMES, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct Qwen3CoderParser {
    inner: TagParser,
}

impl Qwen3CoderParser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        let _ = (thinking, prompt_opens);
        Self {
            inner: TagParser::new(ParseConfig::chatml(thinking, prompt_opens), stops),
        }
    }
}

impl ResponseParser for Qwen3CoderParser {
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
