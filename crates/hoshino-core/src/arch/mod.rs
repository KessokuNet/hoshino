//! Model architectures.
//!
//! Each arch implements [`ModelArch`] over the shared kernels in
//! `hoshino-kernels`; the front-end picks one by name and knows nothing else
//! about it.

pub mod gemma4;
pub mod lfm3;
mod plan;
pub mod qwen35;

pub use gemma4::Gemma4Arch;
pub use lfm3::Lfm3Arch;
pub use plan::{PLANNED, Planned, planned};
pub use qwen35::Qwen35Arch;

/// Why a generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted the end-of-sequence token.
    Eos,
    /// The requested token budget was reached.
    MaxTokens,
    /// The caller asked to stop (client disconnect, deadline).
    Cancelled,
}

/// Generation report shared by every arch backend.
#[derive(Debug, Clone)]
pub struct GenReport {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub generated: Vec<u32>,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms_per_tok: f64,
    pub decode_tok_s: f64,
    pub kv_ops: u64,
    pub sampler_calls: u64,
    pub vram_peak_mb: f64,
    pub stop_reason: StopReason,
}

/// The only thing the front-end may know about a backend.
pub trait ModelArch {
    /// Unique name, e.g. "qwen35".
    fn name(&self) -> &'static str;
    /// Number of transformer layers.
    fn n_layers(&self) -> usize;
    /// Run greedy generation for a tokenized prompt.
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String>;
}
