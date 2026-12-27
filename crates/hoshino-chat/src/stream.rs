//! Incremental parser for model output: separates reasoning, visible content,
//! and tool calls from the raw decoded text as tokens arrive.
//!
//! Mirrors the formats llama.cpp and infr parse:
//! - reasoning blocks: ` thinking...</think>`
//! - tool calls: Hermes/Qwen `<tool_call>{"name":...,"arguments":...}</tool_call>`
//!   and the pipe form `<|tool_call>...</|tool_call|>`
//! - stop sequences end the response before they appear in content.

use serde_json::Value;

/// One streamed piece of a response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

/// Longest marker the parser holds back while streaming.
const HOLD: usize = 16;
const THINK_OPEN: &str = " thinking";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const PIPE_OPEN: &str = "<|tool_call>";
const PIPE_CLOSE: &str = "</|tool_call|>";

#[derive(Debug, Default)]
pub struct ChatStream {
    raw: String,
    stops: Vec<String>,
    sent_reason: usize,
    sent_content: usize,
    thinking: bool,
    done: bool,
}

impl ChatStream {
    pub fn new(stops: Vec<String>, thinking: bool) -> Self {
        Self {
            stops,
            thinking,
            ..Default::default()
        }
    }

    /// Feed a newly decoded piece of text; emits the newly stable deltas.
    pub fn push(&mut self, piece: &str, on_delta: &mut dyn FnMut(Delta)) {
        if self.done {
            return;
        }
        self.raw.push_str(piece);
        self.emit(false, on_delta);
    }

    /// Flush held-back tail at end of generation.
    pub fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        if self.done {
            return;
        }
        self.emit(true, on_delta);
        self.done = true;
    }

    /// Full text seen so far (including markers).
    pub fn raw(&self) -> &str {
        &self.raw
    }

    fn stop_at(&self) -> Option<usize> {
        self.stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.raw.find(s))
            .min()
    }

    fn emit(&mut self, final_flush: bool, on_delta: &mut dyn FnMut(Delta)) {
        let stop = self.stop_at();
        let end = stop.unwrap_or(self.raw.len());

        if self.thinking {
            if let Some(open) = self.raw.find(THINK_OPEN).filter(|&i| i < end) {
                let close = self.raw[open + THINK_OPEN.len()..end]
                    .find(THINK_CLOSE)
                    .map(|i| open + THINK_OPEN.len() + i);
                let r_end = close.unwrap_or(end);
                let limit = if close.is_some() || final_flush {
                    r_end
                } else {
                    r_end.saturating_sub(HOLD)
                };
                if limit > open + THINK_OPEN.len() && self.sent_reason < limit {
                    let from = open + THINK_OPEN.len() + self.sent_reason;
                    self.sent_reason = limit - open - THINK_OPEN.len();
                    on_delta(Delta::Reasoning(self.raw[from..limit].to_string()));
                }
                if let Some(c) = close {
                    let content_start = c + THINK_CLOSE.len();
                    self.emit_content(content_start, end, final_flush, on_delta);
                }
                return;
            }
        }
        self.emit_content(0, end, final_flush, on_delta);
    }

    fn emit_content(
        &mut self,
        start: usize,
        end: usize,
        final_flush: bool,
        on_delta: &mut dyn FnMut(Delta),
    ) {
        let tool = [TOOL_OPEN, PIPE_OPEN]
            .iter()
            .filter_map(|m| self.raw[start..end].find(m).map(|i| (start + i, *m)))
            .min();
        let (c_end, tool_rest) = match tool {
            Some((at, marker)) => (at, Some((at, marker))),
            None => {
                let hold = if final_flush {
                    0
                } else {
                    suffix_prefix(&self.raw[start..end], &[THINK_OPEN, TOOL_OPEN, PIPE_OPEN])
                        .min(end - start)
                };
                (end - hold, None)
            }
        };
        if c_end > start + self.sent_content {
            let from = start + self.sent_content;
            self.sent_content = c_end - start;
            on_delta(Delta::Content(self.raw[from..c_end].to_string()));
        }
        if let Some((at, marker)) = tool_rest {
            let close_marker = if marker == TOOL_OPEN {
                TOOL_CLOSE
            } else {
                PIPE_CLOSE
            };
            let body_start = at + marker.len();
            if let Some(rel) = self.raw[body_start..].find(close_marker) {
                let body = &self.raw[body_start..body_start + rel];
                if let Some(call) = parse_tool_call(body) {
                    on_delta(call);
                }
                let new_end = body_start + rel + close_marker.len();
                if new_end > self.sent_content {
                    self.sent_content = new_end;
                }
            } else if final_flush {
                let body = &self.raw[body_start..];
                if let Some(call) = parse_tool_call(body) {
                    on_delta(call);
                }
                self.sent_content = self.raw.len();
            }
        }
    }
}

fn parse_tool_call(body: &str) -> Option<Delta> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = v
        .get("arguments")
        .map(|a| a.to_string())
        .unwrap_or_else(|| "{}".into());
    Some(Delta::ToolCall { name, arguments })
}

fn suffix_prefix(text: &str, needles: &[&str]) -> usize {
    let mut best = 0;
    for needle in needles {
        let max = needle.len().saturating_sub(1).min(text.len());
        for len in (1..=max).rev() {
            let start = text.len() - len;
            if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
                best = best.max(len);
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_thinking_and_stops() {
        let mut s = ChatStream::new(vec!["<|im_end|>".into()], true);
        let mut out = Vec::new();
        s.push(" thinkinghmm", &mut |d| out.push(d));
        s.push("</think>Hello<|im_end|>", &mut |d| out.push(d));
        s.finish(&mut |d| out.push(d));
        let text: String = out
            .iter()
            .map(|d| match d {
                Delta::Reasoning(t) | Delta::Content(t) => t.clone(),
                Delta::ToolCall { .. } => String::new(),
            })
            .collect();
        assert!(text.contains("hmm"));
        assert!(text.contains("Hello"));
        assert!(!text.contains("<|im_end|>"));
    }

    #[test]
    fn parses_tool_calls() {
        let mut s = ChatStream::new(vec![], false);
        let mut out = Vec::new();
        s.push(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
            &mut |d| out.push(d),
        );
        s.finish(&mut |d| out.push(d));
        assert!(matches!(&out[0], Delta::ToolCall { name, .. } if name == "get_weather"));
    }
}
