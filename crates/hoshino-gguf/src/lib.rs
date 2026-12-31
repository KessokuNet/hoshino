//! GGUF parsing for hoshino: tensor table, metadata and the helpers to read
//! the vocabulary, merges and chat template out of it.
//!
//! Nothing here knows about the Hugging Face cache (`hoshino-hub`), how text
//! is tokenized (`hoshino-text`) or how a prompt is rendered
//! (`hoshino-chat`) — this crate only parses the file format.

pub mod loader;

pub use loader::{
    GgufFile, TensorInfo, metadata_bool_array, metadata_f32, metadata_str, metadata_u32_array,
    metadata_u64, open_gguf, validate_qwen35_q4_k_m,
};
