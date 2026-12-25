//! Text encoding.
//!
//! The tokenizer is built from the GGUF's own vocabulary and merges, so the
//! ids hoshino produces are the ids the model was trained with; nothing here
//! touches the Hub or the prompt format.

pub mod tokenizer;

pub use tokenizer::PromptTokenizer;
