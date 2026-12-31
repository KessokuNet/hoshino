//! Chat prompt rendering from GGUF `tokenizer.chat_template`.
//!
//! Model families ship their prompt format as a Jinja template in the GGUF
//! metadata, so the template is rendered with `hf-chat-template` (minijinja with
//! the transformers-compatible environment), matching Python's
//! `transformers.apply_chat_template` byte-for-byte. A model whose metadata
//! carries no template falls back to plain ChatML.

use hf_chat_template::{ChatTemplate as HfTemplate, Content, Message as HfMessage, RenderInput};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use hoshino_gguf::GgufFile;

/// One message of the conversation, as a chat template sees it.
///
/// `tool_calls`, `tool_call_id`, `name` and any model-specific keys flow
/// through [`extra`](Self::extra) and [`tool_calls`](Self::tool_calls) into the
/// template, which is where per-model tool syntax lives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_content")]
    pub content: String,
    #[serde(default, deserialize_with = "deserialize_null_vec")]
    pub tool_calls: Vec<Value>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn deserialize_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s),
        Some(Value::Array(parts)) => Ok(parts
            .into_iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str).map(str::to_owned))
            .collect::<Vec<_>>()
            .join("")),
        Some(other) => Err(serde::de::Error::custom(format!(
            "message content must be a string or content parts, got {other}"
        ))),
    }
}

fn deserialize_null_vec<'de, D>(deserializer: D) -> Result<Vec<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<Vec<Value>>::deserialize(deserializer)?.unwrap_or_default())
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            extra: Map::new(),
        }
    }
}

/// ChatML fallback for a GGUF that carries no `tokenizer.chat_template`.
pub const DEFAULT_CHAT_TEMPLATE: &str = "{% for message in messages %}{{ bos_token }}{{ message.role }}\n{{ message.content }}{{ eos_token }}\n{% endfor %}{% if add_generation_prompt %}{{ bos_token }}assistant\n{% endif %}";

/// A parsed GGUF chat template.
pub struct ChatTemplate {
    inner: HfTemplate,
    /// The jinja source the template was built from. `/props` has to hand it
    /// to a client verbatim, and a compiled template cannot be printed back.
    source: String,
}

impl ChatTemplate {
    /// Read `tokenizer.chat_template` from the GGUF, or the ChatML fallback.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        let source = file
            .chat_template()
            .unwrap_or(DEFAULT_CHAT_TEMPLATE)
            .to_string();
        Self::new(source)
    }

    pub fn new(source: String) -> Result<Self, String> {
        HfTemplate::from_str(&source)
            .map(|inner| Self { inner, source })
            .map_err(|e| format!("chat template does not parse: {e}"))
    }

    /// The jinja source, as it was read from the GGUF.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Render `messages` into the model's prompt text.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String, String> {
        self.render_tools(
            messages,
            add_generation_prompt,
            enable_thinking,
            None,
            bos_token,
            eos_token,
            &[],
        )
    }

    /// [`render`](Self::render) plus the OpenAI `reasoning_effort` string, when
    /// the client sent one. `None` leaves the name undefined in the template.
    pub fn render_with(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String, String> {
        self.render_tools(
            messages,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
            bos_token,
            eos_token,
            &[],
        )
    }

    /// Render with OpenAI tool definitions (`tools`) in the template context.
    /// Templates that support tool calling render them in the model's own
    /// format; templates that ignore `tools` are unaffected.
    #[allow(clippy::too_many_arguments)]
    pub fn render_tools(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        bos_token: &str,
        eos_token: &str,
        tools: &[Value],
    ) -> Result<String, String> {
        let msgs: Vec<HfMessage> = messages.iter().map(message_to_hf).collect();
        let mut input = RenderInput {
            messages: msgs,
            tools: tools.to_vec(),
            add_generation_prompt,
            ..Default::default()
        };
        input
            .extra
            .insert("enable_thinking".into(), Value::Bool(enable_thinking));
        input
            .extra
            .insert("bos_token".into(), Value::String(bos_token.into()));
        input
            .extra
            .insert("eos_token".into(), Value::String(eos_token.into()));
        if let Some(e) = reasoning_effort {
            input
                .extra
                .insert("reasoning_effort".into(), Value::String(e.into()));
        }
        self.inner
            .render(&input)
            .map_err(|e| format!("chat template failed: {e}"))
    }
}

fn message_to_hf(m: &ChatMessage) -> HfMessage {
    let mut extra = m.extra.clone();
    if let Some(id) = extra.remove("tool_call_id") {
        extra.insert("tool_call_id".into(), id);
    }
    HfMessage {
        role: m.role.clone(),
        content: Some(Content::Text(m.content.clone())),
        tool_calls: m.tool_calls.clone(),
        extra,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const DEFAULT_MODEL: &str = "/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf";

    #[test]
    fn fallback_template_is_chatml() {
        let t = ChatTemplate::new(DEFAULT_CHAT_TEMPLATE.to_string()).unwrap();
        let out = t
            .render(&[ChatMessage::new("user", "hi")], true, false, "", "")
            .unwrap();
        assert!(out.contains("user"));
        assert!(out.contains("hi"));
    }

    #[test]
    fn null_content_and_tool_calls_deserialize() {
        let msgs: Vec<ChatMessage> = serde_json::from_str(
            r#"[
                {"role":"assistant","content":null,"tool_calls":[{"id":"a"}]},
                {"role":"user","content":[{"type":"text","text":"hi"},{"type":"text","text":" there"}]}
            ]"#,
        )
        .unwrap();
        assert_eq!(msgs[0].content, "");
        assert_eq!(msgs[0].tool_calls.len(), 1);
        assert_eq!(msgs[1].content, "hi there");
    }

    #[test]
    fn gemma4_template_renders_its_turn_format() {
        let Ok(path) = std::env::var("HOSHINO_GEMMA4_GGUF") else {
            return;
        };
        if !PathBuf::from(&path).is_file() {
            eprintln!("skipping: {path} absent");
            return;
        }
        let file = hoshino_gguf::open_gguf(&PathBuf::from(&path)).expect("open real GGUF");
        let t = ChatTemplate::from_gguf(&file).expect("parse GGUF chat template");
        let msgs = [
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Hello"),
        ];
        let out = t.render(&msgs, true, false, "<bos>", "<turn|>").unwrap();
        assert_eq!(
            out,
            "<bos><|turn>system\nYou are helpful.<turn|>\n<|turn>user\nHello<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn real_gguf_chat_template_renders() {
        let path = PathBuf::from(
            std::env::var("HOSHINO_Q4K_GGUF").unwrap_or_else(|_| DEFAULT_MODEL.into()),
        );
        if !path.exists() {
            eprintln!(
                "skipping chat template check: {} not present",
                path.display()
            );
            return;
        }
        let file = hoshino_gguf::open_gguf(&path).expect("open real GGUF");
        let t = ChatTemplate::from_gguf(&file).expect("parse GGUF chat template");
        let msgs = [
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi there"),
            ChatMessage::new("user", "Bye"),
        ];
        let out = t.render(&msgs, true, false, "", "").unwrap();
        println!("{out}");
        assert!(out.contains("Hello"));
    }
}
