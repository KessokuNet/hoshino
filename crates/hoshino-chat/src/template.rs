//! Chat prompt rendering from GGUF `tokenizer.chat_template`.
//!
//! Model families ship their prompt format as a Jinja template in the GGUF
//! metadata (Qwen3.5's is ChatML-shaped with an optional thinking block), so
//! the template is rendered with minijinja instead of hardcoding one family's
//! layout. A model whose metadata carries no template falls back to the
//! plain ChatML form below.

use minijinja::{Environment, Error, ErrorKind, Value};
use serde::{Deserialize, Serialize};

use hoshino_gguf::GgufFile;

/// One message of the conversation, as a chat template sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// ChatML fallback for a GGUF that carries no `tokenizer.chat_template`.
pub const DEFAULT_CHAT_TEMPLATE: &str =
    "{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}";

/// Render context: `messages` plus the switches the GGUF templates read
/// (`add_generation_prompt`, `enable_thinking`; `tools`/`add_vision_id` are
/// part of the templates' contract and stay empty/false).
#[derive(Serialize)]
struct TemplateContext<'a> {
    messages: &'a [ChatMessage],
    add_generation_prompt: bool,
    add_vision_id: bool,
    enable_thinking: bool,
    #[serde(default)]
    bos_token: &'a str,
    #[serde(default)]
    eos_token: &'a str,
    /// Omitted when the request did not set one, so a template that branches
    /// on `reasoning_effort is defined` does not see a null.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    tools: Option<Vec<()>>,
}

/// Instruction budget for one render: the template comes out of an untrusted
/// GGUF, and a looping one would otherwise pin the process on the first request.
const CHAT_TEMPLATE_FUEL: u64 = 100_000_000;

/// Jinja2's `iterable` test: strings, sequences, maps and lazy iterables.
/// minijinja has no such test, but templates use it to tell a list of messages
/// from a single string.
fn is_iterable(value: &Value) -> bool {
    use minijinja::value::ValueKind as K;
    matches!(
        value.kind(),
        K::Undefined | K::String | K::Bytes | K::Seq | K::Map | K::Iterable
    )
}

/// Jinja2's `sequence` test: has a length and is indexable.
fn is_sequence(value: &Value) -> bool {
    use minijinja::value::ValueKind as K;
    matches!(
        value.kind(),
        K::Undefined | K::String | K::Bytes | K::Seq | K::Map
    )
}

/// A parsed GGUF chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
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
        let mut env = Environment::new();
        // llama.cpp renders chat templates with Jinja's trim/lstrip blocks on
        // (its lexer always sets both), and it bounds the render: the template
        // is untrusted input from a published GGUF.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_fuel(Some(CHAT_TEMPLATE_FUEL));
        // Render values the way Python's Jinja2 does: True/False/None, float repr,
        // single-quoted containers. See crate::pystr.
        env.set_formatter(crate::pystr::formatter);
        env.add_filter("string", crate::pystr::string_filter);
        env.add_filter("join", crate::pystr::join_filter);
        env.add_filter("upper", crate::pystr::upper_filter);
        env.add_filter("lower", crate::pystr::lower_filter);
        env.add_filter("capitalize", crate::pystr::capitalize_filter);
        env.add_filter("trim", crate::pystr::trim_filter);
        env.add_filter("replace", crate::pystr::replace_filter);
        env.add_filter("title", crate::pystr::title_filter);
        // HF templates call Python's str/dict/list methods; minijinja-contrib's
        // pycompat is the same shim llama.cpp's minja provides.
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_test("iterable", is_iterable);
        env.add_test("sequence", is_sequence);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat", source)
            .map_err(|e| format!("chat template does not parse: {e}"))?;
        Ok(Self { env })
    }

    /// Render `messages` into the model's prompt text.
    ///
    /// `enable_thinking` is the Qwen3.5 switch for the reasoning block; models
    /// whose template ignores it are unaffected.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String, String> {
        self.render_with(messages, add_generation_prompt, enable_thinking, None, bos_token, eos_token)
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
        let template = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = TemplateContext {
            messages,
            add_generation_prompt,
            add_vision_id: false,
            enable_thinking,
            reasoning_effort,
            bos_token,
            eos_token,
            tools: Option::<Vec<()>>::None,
        };
        template
            .render(Value::from_serialize(&ctx))
            .map_err(|e| format!("chat template failed: {e}"))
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
        assert_eq!(
            out,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn reasoning_effort_is_undefined_until_set() {
        let t = ChatTemplate::new(
            "{% if reasoning_effort is defined %}{{ reasoning_effort }}{% else %}unset{% endif %}-{{ enable_thinking }}".into(),
        )
        .unwrap();
        let msgs = [ChatMessage::new("user", "hi")];
        // pycompat renders bools the way Jinja does, `True`/`False`.
        assert_eq!(t.render(&msgs, false, false, "", "").unwrap(), "unset-False");
        assert_eq!(
            t.render_with(&msgs, false, true, Some("low")).unwrap(),
            "low-True"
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
        assert!(out.starts_with("<|im_start|>system\nYou are helpful.<|im_end|>\n"));
        assert!(out.contains("<|im_start|>user\nHello<|im_end|>\n"));
        assert!(out.contains("<|im_start|>assistant\nHi there<|im_end|>\n"));
        assert!(out.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let thinking = t.render(&msgs, true, true, "", "").unwrap();
        assert!(thinking.ends_with("<|im_start|>assistant\n<think>\n"));
    }
}
