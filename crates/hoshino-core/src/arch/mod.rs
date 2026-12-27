//! Model architectures.
//!
//! Each arch implements [`ModelArch`] over the shared kernels in
//! `hoshino-kernels`; the front-end picks one by name and knows nothing else
//! about it.

pub mod delta;
pub mod dense;
pub mod dory2;
pub mod forward;
pub mod gemma4;
mod hadamard;
pub mod hc;
pub mod head;
pub mod lfm3;
pub mod moe;
mod plan;
pub mod ple;
pub mod qwen35;
pub mod qwen4exp;
pub mod scale;

pub use dory2::Dory2Arch;
pub use forward::Qwen4expArch;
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
    /// Routed-expert slice lookups during the run, and how many found the
    /// slice already uploaded. Both zero for an arch that does not cache them.
    pub expert_lookups: u64,
    pub expert_hits: u64,
    /// Prompt tokens restored from the prefix cache before prefill ran.
    /// Zero when the cache is off or the prompt is shorter than one grid step.
    pub prefix_cached: usize,
    pub vram_peak_mb: f64,
    pub stop_reason: StopReason,
}

/// The only thing the front-end may know about a backend.
///
/// `serve` holds one of these. A new architecture is served as soon as it
/// implements the trait and `load_arch` constructs it; the HTTP layer does
/// not name architectures.
pub trait ModelArch: Send {
    /// Unique name, e.g. "qwen35".
    fn name(&self) -> &'static str;
    /// Number of transformer layers.
    fn n_layers(&self) -> usize;
    /// Run generation for a tokenized prompt. Sampling follows
    /// [`crate::GenerateOptions`]; the CLI passes a greedy one.
    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String>;
    /// Same as [`generate`](Self::generate), calling `on_token` for each emitted
    /// token. Returning `false` stops at the next token boundary and the report
    /// says [`StopReason::Cancelled`].
    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenReport, String>;
}
