use super::ResponseParser;
use super::tags::{ParseConfig, TOOL_TAGS_HERMES, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct FunctionaryParser {
    inner: TagParser,
}
impl FunctionaryParser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        let _ = (thinking, prompt_opens);
        Self {
            inner: TagParser::new(
                ParseConfig {
                    think_open: None,
                    think_close: "</think>",
                    start_in_think: false,
                    trim_think: false,
                    trim_content_start: false,
                    tool_tags: TOOL_TAGS_HERMES,
                    parse_tool_calls: true,
                },
                stops,
            ),
        }
    }
}
impl ResponseParser for FunctionaryParser {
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
