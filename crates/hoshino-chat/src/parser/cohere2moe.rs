use super::ResponseParser;
use super::tags::{ParseConfig, TOOL_TAGS_HERMES, TagParser};
use crate::stream::{ChatOutput, Delta};

pub struct Cohere2MoeParser {
    inner: TagParser,
}
impl Cohere2MoeParser {
    pub fn new(stops: Vec<String>, thinking: bool, prompt_opens: bool) -> Self {
        Self {
            inner: TagParser::new(
                ParseConfig {
                    think_open: thinking.then_some(" thinking"),
                    think_close: "</think>",
                    start_in_think: thinking && prompt_opens,
                    trim_think: true,
                    trim_content_start: true,
                    tool_tags: TOOL_TAGS_HERMES,
                    parse_tool_calls: true,
                },
                stops,
            ),
        }
    }
}
impl ResponseParser for Cohere2MoeParser {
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
