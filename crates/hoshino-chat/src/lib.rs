//! Chat prompt rendering.
//!
//! hoshino does not hardcode a family's prompt layout: the template a GGUF
//! ships in `tokenizer.chat_template` is rendered with minijinja, the same way
//! llama.cpp uses minja. A model without one falls back to plain ChatML.

pub mod pystr;
pub mod template;

pub use template::{ChatMessage, ChatTemplate, DEFAULT_CHAT_TEMPLATE};
