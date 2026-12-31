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

pub use dory2::{Dory2Arch, DoryKvMode};
pub use forward::Qwen4expArch;
pub use gemma4::Gemma4Arch;
pub use lfm3::Lfm3Arch;
pub use plan::{PLANNED, Planned, planned};
pub use qwen35::Qwen35Arch;

/// Shared early-exit probe for prefill and decode loops.
pub(crate) fn cancel_requested(cancel: Option<&std::sync::atomic::AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
}

/// Construct a [`ModelArch`] from a parsed GGUF. Shared by the CLI and benches.
pub fn load_arch(
    gguf: &hoshino_gguf::GgufFile,
    family: &str,
    ctx: usize,
    cfg: &crate::TrunkConfig,
) -> Result<Box<dyn ModelArch>, String> {
    match family {
        "qwen35" => {
            hoshino_gguf::validate_qwen35_q4_k_m(gguf)?;
            let eos_id = gguf.eos_id().unwrap_or(248046);
            let mut arch = Qwen35Arch::new(gguf, eos_id);
            arch.setup(gguf, ctx, cfg)?;
            Ok(Box::new(arch))
        }
        "lfm3" => {
            let eos_id = gguf
                .eos_id()
                .ok_or("GGUF is missing tokenizer.ggml.eos_token_id")?;
            let mut arch = Lfm3Arch::new(gguf, eos_id)?;
            arch.setup(gguf, ctx, cfg)?;
            Ok(Box::new(arch))
        }
        "dory2" => {
            let eos_id = gguf
                .eos_id()
                .ok_or("GGUF is missing tokenizer.ggml.eos_token_id")?;
            let mut arch = Dory2Arch::new(eos_id);
            arch.setup(gguf, ctx, cfg)?;
            Ok(Box::new(arch))
        }
        "qwen4exp" => {
            let eos_id = gguf
                .eos_id()
                .ok_or("GGUF is missing tokenizer.ggml.eos_token_id")?;
            let mut arch = Qwen4expArch::new(eos_id);
            arch.setup(gguf, ctx, cfg)?;
            Ok(Box::new(arch))
        }
        other => match planned(other) {
            Some(arch) => Err(arch.unimplemented()),
            None => Err(format!(
                "unsupported model architecture '{other}', expected qwen35, lfm3, dory2 or qwen4exp"
            )),
        },
    }
}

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
    /// One entry per generated token, in order, when the request asked for
    /// logprobs. Empty otherwise, because reporting them needs the logits on
    /// the host, which costs a device sync per token.
    pub logprobs: Vec<crate::sample::TokenLogprob>,
}

impl GenReport {
    /// Empty report for a generation cancelled before it produced a token.
    pub fn cancelled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            gen_tokens: 0,
            generated: Vec::new(),
            prefill_ms: 0.0,
            prefill_tok_s: 0.0,
            decode_ms_per_tok: 0.0,
            decode_tok_s: 0.0,
            kv_ops: 0,
            sampler_calls: 0,
            expert_lookups: 0,
            expert_hits: 0,
            prefix_cached: 0,
            vram_peak_mb: 0.0,
            stop_reason: StopReason::Cancelled,
            logprobs: Vec::new(),
        }
    }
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
