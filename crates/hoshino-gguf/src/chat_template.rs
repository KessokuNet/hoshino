//! Chat prompt rendering from GGUF `tokenizer.chat_template`.
//!
//! Model families ship their prompt format as a Jinja template in the GGUF
//! metadata (Qwen3.5's is ChatML-shaped with an optional thinking block), so
//! the template is rendered with minijinja instead of hardcoding one family's
//! layout. A model whose metadata carries no template falls back to the
//! plain ChatML form below.

use minijinja::value::Serde;
use minijinja::{Environment, Error, ErrorKind, Value};
use serde::Serialize;

use crate::loader::{GgufFile, metadata_str};

/// One message of the conversation, as a chat template sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
pub const DEFAULT_CHAT_TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.role }}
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
    tools: Option<Vec<()>>,
}

/// A parsed GGUF chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
}

impl ChatTemplate {
    /// Read `tokenizer.chat_template` from the GGUF, or the ChatML fallback.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        let source = metadata_str(&file.metadata, "tokenizer.chat_template")
            .unwrap_or(DEFAULT_CHAT_TEMPLATE)
            .to_string();
        Self::new(source)
    }

    pub fn new(source: String) -> Result<Self, String> {
        let mut env = Environment::new();
        env.add_template_owned("chat", source)
            .map_err(|e| format!("chat template does not parse: {e}"))?;
        // Models call `raise_exception('...')` for invalid message layouts;
        // surface it as an ordinary render failure.
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        // GGUF templates are written for Python's `str` (llama.cpp's minja
        // provides the same shims), so add the handful of string methods the
        // Qwen3.5 template calls.
        env.set_unknown_method_callback(|_state, value, method, args| {
            let s = value
                .as_str()
                .ok_or_else(|| Error::new(ErrorKind::UnknownMethod, "not a string"))?;
            let arg = |i: usize| -> Result<&str, Error> {
                args.get(i)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "expected a string"))
            };
            match method {
                "startswith" => Ok(Value::from(s.starts_with(arg(0)?))),
                "endswith" => Ok(Value::from(s.ends_with(arg(0)?))),
                "split" => Ok(Value::from(
                    s.split(arg(0)?).map(str::to_string).collect::<Vec<_>>(),
                )),
                "strip" => {
                    let chars: Vec<char> = arg(0)?.chars().collect();
                    Ok(Value::from(s.trim_matches(&chars[..]).to_string()))
                }
                "lstrip" => {
                    let chars: Vec<char> = arg(0)?.chars().collect();
                    Ok(Value::from(s.trim_start_matches(&chars[..]).to_string()))
                }
                "rstrip" => {
                    let chars: Vec<char> = arg(0)?.chars().collect();
                    Ok(Value::from(s.trim_end_matches(&chars[..]).to_string()))
                }
                other => Err(Error::new(
                    ErrorKind::UnknownMethod,
                    format!("string has no method named {other}"),
                )),
            }
        });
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
    ) -> Result<String, String> {
        let template = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = TemplateContext {
            messages,
            add_generation_prompt,
            add_vision_id: false,
            enable_thinking,
            tools: Option::<Vec<()>>::None,
        };
        template
            .render(Value::from(Serde(&ctx)))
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
            .render(
                &[ChatMessage::new("user", "hi")],
                true,
                false,
            )
            .unwrap();
        assert_eq!(out, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn real_gguf_chat_template_renders() {
        let path = PathBuf::from(
            std::env::var("HOSHINO_Q4K_GGUF").unwrap_or_else(|_| DEFAULT_MODEL.into()),
        );
        if !path.exists() {
            eprintln!("skipping chat template check: {} not present", path.display());
            return;
        }
        let file = crate::open_gguf(&path).expect("open real GGUF");
        let t = ChatTemplate::from_gguf(&file).expect("parse GGUF chat template");
        let msgs = [
            ChatMessage::new("system", "You are helpful."),
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi there"),
            ChatMessage::new("user", "Bye"),
        ];
        let out = t.render(&msgs, true, false).unwrap();
        assert!(out.starts_with("<|im_start|>system\nYou are helpful.<|im_end|>\n"));
        assert!(out.contains("<|im_start|>user\nHello<|im_end|>\n"));
        assert!(out.contains("<|im_start|>assistant\nHi there<|im_end|>\n"));
        assert!(out.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let thinking = t.render(&msgs, true, true).unwrap();
        assert!(thinking.ends_with("<|im_start|>assistant\n<think>\n"));
    }
}
