//! Stream state machine shared by the model-specific parsers.

use serde_json::{Map, Value};

use super::ResponseParser;
use crate::stream::{ChatOutput, Delta};

pub const THINK_OPEN: &str = concat!("<", "think", ">");
pub const THINK_CLOSE: &str = "</think>";

/// How a particular model family frames reasoning and tool calls.
#[derive(Debug, Clone)]
pub struct ParseConfig {
    /// Opening marker to look for in generated content, or `None` when the
    /// generation prompt already opened thinking (or thinking is off).
    pub think_open: Option<&'static str>,
    pub think_close: &'static str,
    /// The prompt already ended inside a thinking block.
    pub start_in_think: bool,
    /// Match the templates that normalize the newlines around the close tag.
    pub trim_think: bool,
    pub trim_content_start: bool,
    /// `(open, close)` marker pairs for tool calls.
    pub tool_tags: &'static [(&'static str, &'static str)],
    pub parse_tool_calls: bool,
}

pub const TOOL_TAGS_HERMES: &[(&str, &str)] = &[
    ("<tool_call>", "</tool_call>"),
    ("<|tool_call>", "</|tool_call|>"),
];

pub const TOOL_TAGS_NONE: &[(&str, &str)] = &[];

impl ParseConfig {
    pub fn chatml(thinking: bool, prompt_opens: bool) -> Self {
        Self {
            think_open: thinking.then_some(THINK_OPEN),
            think_close: THINK_CLOSE,
            start_in_think: thinking && prompt_opens,
            trim_think: true,
            trim_content_start: true,
            tool_tags: TOOL_TAGS_HERMES,
            parse_tool_calls: true,
        }
    }

    pub fn lfm(thinking: bool, prompt_opens: bool) -> Self {
        Self {
            think_open: thinking.then_some(THINK_OPEN),
            think_close: THINK_CLOSE,
            start_in_think: thinking && prompt_opens,
            trim_think: false,
            trim_content_start: false,
            tool_tags: TOOL_TAGS_HERMES,
            parse_tool_calls: true,
        }
    }

    pub fn plain() -> Self {
        Self {
            think_open: None,
            think_close: THINK_CLOSE,
            start_in_think: false,
            trim_think: false,
            trim_content_start: false,
            tool_tags: TOOL_TAGS_NONE,
            parse_tool_calls: false,
        }
    }
}

enum Phase {
    Think,
    Content,
}

enum Marker {
    Think(usize),
    Tool(usize, usize),
}

pub struct TagParser {
    raw: String,
    output: ChatOutput,
    stops: Vec<String>,
    config: ParseConfig,
    phase: Phase,
    reason_scan: usize,
    content_scan: usize,
    trim_leading: bool,
    done: bool,
}

impl TagParser {
    pub fn new(config: ParseConfig, stops: Vec<String>) -> Self {
        let phase = if config.start_in_think {
            Phase::Think
        } else {
            Phase::Content
        };
        let trim_leading = config.trim_content_start;
        Self {
            raw: String::new(),
            output: ChatOutput::default(),
            stops,
            config,
            phase,
            reason_scan: 0,
            content_scan: 0,
            trim_leading,
            done: false,
        }
    }

    fn stop_at(&self) -> Option<usize> {
        self.stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.raw.find(s))
            .min()
    }

    fn dispatch(&mut self, delta: Delta, on_delta: &mut dyn FnMut(Delta)) {
        self.output.apply(&delta);
        on_delta(delta);
    }

    fn emit(&mut self, final_flush: bool, on_delta: &mut dyn FnMut(Delta)) {
        let end = self.stop_at().unwrap_or(self.raw.len());
        loop {
            match self.phase {
                Phase::Think => {
                    if self.config.trim_think && self.reason_scan == 0 {
                        let bytes = self.raw.as_bytes();
                        while self.reason_scan < end
                            && matches!(bytes[self.reason_scan], b'\n' | b'\r')
                        {
                            self.reason_scan += 1;
                        }
                    }
                    if self.reason_scan >= end {
                        break;
                    }
                    let close = self.config.think_close;
                    let activated = self.raw[self.reason_scan..end]
                        .find(close)
                        .map(|i| self.reason_scan + i);
                    if let Some(close_at) = activated {
                        let mut text_end = close_at;
                        if self.config.trim_think {
                            while text_end > self.reason_scan
                                && self.raw.as_bytes()[text_end - 1] == b'\n'
                            {
                                text_end -= 1;
                            }
                        }
                        if text_end > self.reason_scan {
                            let text = self.raw[self.reason_scan..text_end].to_string();
                            self.reason_scan = text_end;
                            self.dispatch(Delta::Reasoning(text), on_delta);
                        }
                        self.reason_scan = close_at + close.len();
                        self.content_scan = self.reason_scan;
                        self.phase = Phase::Content;
                        continue;
                    }
                    let slice = &self.raw[self.reason_scan..end];
                    let hold = if final_flush {
                        0
                    } else {
                        suffix_prefix(slice, &[close])
                    };
                    let mut take_end = end - hold;
                    if self.config.trim_think {
                        while take_end > self.reason_scan
                            && self.raw.as_bytes()[take_end - 1] == b'\n'
                        {
                            take_end -= 1;
                        }
                    }
                    if take_end > self.reason_scan {
                        let text = self.raw[self.reason_scan..take_end].to_string();
                        self.reason_scan = take_end;
                        self.dispatch(Delta::Reasoning(text), on_delta);
                    }
                    break;
                }
                Phase::Content => {
                    if self.trim_leading {
                        let bytes = self.raw.as_bytes();
                        while self.content_scan < end && bytes[self.content_scan] == b'\n' {
                            self.content_scan += 1;
                        }
                        if self.content_scan < end {
                            self.trim_leading = false;
                        }
                    }
                    if self.content_scan >= end {
                        break;
                    }
                    let next = self.next_marker(end);
                    match next {
                        Some(Marker::Think(at)) => {
                            let open = self.config.think_open.take().expect("think marker");
                            if at > self.content_scan {
                                let text = self.raw[self.content_scan..at].to_string();
                                self.content_scan = at;
                                self.dispatch(Delta::Content(text), on_delta);
                            }
                            self.phase = Phase::Think;
                            self.reason_scan = at + open.len();
                            self.content_scan = self.reason_scan;
                        }
                        Some(Marker::Tool(at, idx)) => {
                            if at > self.content_scan {
                                let text = self.raw[self.content_scan..at].to_string();
                                self.content_scan = at;
                                self.dispatch(Delta::Content(text), on_delta);
                            }
                            let (open, close) = self.config.tool_tags[idx];
                            let body_start = at + open.len();
                            if body_start > end {
                                if final_flush {
                                    self.content_scan = end;
                                }
                                break;
                            }
                            let closed = self.raw[body_start..end]
                                .find(close)
                                .map(|i| body_start + i);
                            if let Some(close_at) = closed {
                                let body = self.raw[body_start..close_at].to_string();
                                self.content_scan = close_at + close.len();
                                for call in parse_tool_calls(&body) {
                                    self.dispatch(call, on_delta);
                                }
                            } else if final_flush {
                                let body = self.raw[body_start..end].to_string();
                                self.content_scan = end;
                                for call in parse_tool_calls(&body) {
                                    self.dispatch(call, on_delta);
                                }
                                break;
                            } else {
                                break;
                            }
                        }
                        None => {
                            let mut needles: Vec<&str> = Vec::new();
                            if let Some(open) = self.config.think_open {
                                needles.push(open);
                            }
                            if self.config.parse_tool_calls {
                                for (open, _) in self.config.tool_tags {
                                    needles.push(open);
                                }
                            }
                            let slice = &self.raw[self.content_scan..end];
                            let hold = if final_flush {
                                0
                            } else {
                                suffix_prefix(slice, &needles)
                            };
                            let take_end = end - hold;
                            if take_end > self.content_scan {
                                let text = self.raw[self.content_scan..take_end].to_string();
                                self.content_scan = take_end;
                                self.dispatch(Delta::Content(text), on_delta);
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    fn next_marker(&self, end: usize) -> Option<Marker> {
        let slice = &self.raw[self.content_scan..end];
        let mut next: Option<Marker> = None;
        if let Some(open) = self.config.think_open {
            if let Some(rel) = slice.find(open) {
                next = Some(Marker::Think(self.content_scan + rel));
            }
        }
        if self.config.parse_tool_calls {
            for (idx, (open, _)) in self.config.tool_tags.iter().enumerate() {
                if let Some(rel) = slice.find(open) {
                    let at = self.content_scan + rel;
                    let earlier = match next {
                        Some(Marker::Think(pos)) | Some(Marker::Tool(pos, _)) => at < pos,
                        None => true,
                    };
                    if earlier {
                        next = Some(Marker::Tool(at, idx));
                    }
                }
            }
        }
        next
    }
}

impl ResponseParser for TagParser {
    fn push(&mut self, piece: &str, on_delta: &mut dyn FnMut(Delta)) {
        if self.done {
            return;
        }
        self.raw.push_str(piece);
        self.emit(false, on_delta);
    }

    fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        if self.done {
            return;
        }
        self.emit(true, on_delta);
        self.done = true;
    }

    fn raw(&self) -> &str {
        &self.raw
    }

    fn output(&self) -> &ChatOutput {
        &self.output
    }
}

fn parse_tool_calls(body: &str) -> Vec<Delta> {
    let trimmed = body.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return parse_json_tool_calls(trimmed);
    }
    parse_xml_tool_calls(body)
}

fn parse_json_tool_calls(body: &str) -> Vec<Delta> {
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return Vec::new();
    };
    let values: Vec<&Value> = match &value {
        Value::Array(items) => items.iter().collect(),
        Value::Object(map) => match map.get("tool_calls").and_then(|v| v.as_array()) {
            Some(items) => items.iter().collect(),
            None => vec![&value],
        },
        _ => return Vec::new(),
    };
    values.into_iter().filter_map(json_call).collect()
}

fn json_call(value: &Value) -> Option<Delta> {
    let name = value.get("name")?.as_str()?.to_string();
    let arguments = match value.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "{}".to_string(),
    };
    Some(Delta::ToolCall { name, arguments })
}

fn parse_xml_tool_calls(body: &str) -> Vec<Delta> {
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find("<function=") {
        let name_start = cursor + rel + "<function=".len();
        let Some(gt) = body[name_start..].find('>') else {
            break;
        };
        let name = body[name_start..name_start + gt].trim().to_string();
        let mut pos = name_start + gt + 1;
        let fn_end = body[pos..]
            .find("</function>")
            .map(|i| pos + i)
            .unwrap_or(body.len());
        let mut args = Map::new();
        while let Some(p) = body[pos..fn_end].find("<parameter=") {
            let p_start = pos + p + "<parameter=".len();
            let Some(p_gt) = body[p_start..fn_end].find('>') else {
                break;
            };
            let key = body[p_start..p_start + p_gt].trim().to_string();
            let val_start = p_start + p_gt + 1;
            let Some(v_rel) = body[val_start..fn_end].find("</parameter>") else {
                break;
            };
            let val_end = val_start + v_rel;
            let raw = body[val_start..val_end].trim_matches(['\n', '\r']);
            let value = serde_json::from_str::<Value>(raw)
                .unwrap_or_else(|_| Value::String(raw.to_string()));
            args.insert(key, value);
            pos = val_end + "</parameter>".len();
        }
        calls.push(Delta::ToolCall {
            name,
            arguments: Value::Object(args).to_string(),
        });
        cursor = fn_end.saturating_add("</function>".len()).min(body.len());
        if cursor <= name_start {
            break;
        }
    }
    calls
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

    fn drain(parser: &mut TagParser, pieces: &[&str]) -> Vec<Delta> {
        let mut out = Vec::new();
        for piece in pieces {
            parser.push(piece, &mut |d| out.push(d));
        }
        parser.finish(&mut |d| out.push(d));
        out
    }

    fn text(deltas: &[Delta]) -> String {
        deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Reasoning(t) | Delta::Content(t) => Some(t.as_str()),
                Delta::ToolCall { .. } => None,
            })
            .collect()
    }

    #[test]
    fn prefill_opens_thinking() {
        let mut p = TagParser::new(ParseConfig::chatml(true, true), vec![]);
        let out = drain(&mut p, &["I should answer", "\n</think>\n\nHello"]);
        assert!(out.contains(&Delta::Reasoning("I should answer".into())));
        assert!(out.contains(&Delta::Content("Hello".into())));
        assert_eq!(p.output().reasoning, "I should answer");
        assert_eq!(p.output().content, "Hello");
    }

    #[test]
    fn opens_thinking_in_output() {
        let mut p = TagParser::new(ParseConfig::chatml(true, false), vec![]);
        let out = drain(&mut p, &[THINK_OPEN, "hmm", THINK_CLOSE, "Hello"]);
        assert!(out.contains(&Delta::Reasoning("hmm".into())));
        assert!(out.contains(&Delta::Content("Hello".into())));
    }

    #[test]
    fn lfm_keeps_newlines() {
        let mut p = TagParser::new(ParseConfig::lfm(true, true), vec![]);
        drain(&mut p, &["\nhi\n", "</think>\nok"]);
        assert_eq!(p.output().reasoning, "\nhi\n");
        assert_eq!(p.output().content, "\nok");
    }

    #[test]
    fn thinking_off_is_content_only() {
        let mut p = TagParser::new(ParseConfig::chatml(false, false), vec![]);
        let out = drain(&mut p, &["Hello"]);
        assert_eq!(out, vec![Delta::Content("Hello".into())]);
    }

    #[test]
    fn stops_cut_output() {
        let mut p = TagParser::new(ParseConfig::chatml(true, true), vec!["<|im_end|>".into()]);
        let out = drain(&mut p, &["hmm", "</think>Hello<|im_end|>world"]);
        let text = text(&out);
        assert!(text.contains("Hello"));
        assert!(!text.contains("world"));
        assert!(!text.contains("<|im_end|>"));
    }

    #[test]
    fn parses_json_tool_call() {
        let mut p = TagParser::new(ParseConfig::chatml(false, false), vec![]);
        let out = drain(
            &mut p,
            &[
                "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
            ],
        );
        assert!(matches!(&out[0], Delta::ToolCall { name, .. } if name == "get_weather"));
    }

    #[test]
    fn parses_xml_tool_call() {
        let mut p = TagParser::new(ParseConfig::chatml(true, true), vec![]);
        let close = format!("{THINK_CLOSE}\n\n");
        let out = drain(
            &mut p,
            &[
                &close,
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            ],
        );
        let call = out
            .iter()
            .find_map(|d| match d {
                Delta::ToolCall { name, arguments } => Some((name, arguments)),
                _ => None,
            })
            .expect("tool call");
        assert_eq!(call.0, "get_weather");
        let args: Value = serde_json::from_str(call.1).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn holds_partial_markers_across_chunks() {
        let mut p = TagParser::new(ParseConfig::chatml(false, false), vec![]);
        let out = drain(
            &mut p,
            &[
                "a<tool_ca",
                "ll>{\"name\":\"x\",\"arguments\":{}}</tool_call>b",
            ],
        );
        assert!(
            out.iter()
                .any(|d| matches!(d, Delta::Content(t) if t == "a"))
        );
        assert!(
            out.iter()
                .any(|d| matches!(d, Delta::ToolCall { name, .. } if name == "x"))
        );
        assert!(
            out.iter()
                .any(|d| matches!(d, Delta::Content(t) if t == "b"))
        );
    }
}
