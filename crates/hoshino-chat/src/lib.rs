//! Chat prompt rendering.
//!
//! hoshino does not hardcode a family's prompt layout: the template a GGUF
//! ships in `tokenizer.chat_template` is rendered with `hf-chat-template`, the
//! same way Python's `transformers` and llama.cpp's minja do. A model without
//! one falls back to plain ChatML.

pub mod stream;
pub mod template;

pub use stream::{ChatStream, Delta};
pub use template::{ChatMessage, ChatTemplate, DEFAULT_CHAT_TEMPLATE};
