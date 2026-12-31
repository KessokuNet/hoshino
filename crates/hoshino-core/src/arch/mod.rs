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
pub mod inkling2;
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

/// Tokens per prefill chunk. llama.cpp calls this the ubatch: a chunk keeps the
/// kernels in their efficient tile range on a long prompt and makes progress
/// countable in tokens rather than layers.
pub const PREFILL_CHUNK: usize = 512;

/// Run a prompt through its prefill one chunk at a time, reporting progress.
///
/// A prefill is resumable — it starts at `state.tokens.len()` — so each call
/// only embeds and runs the tokens the previous chunk left out. `run` is the
/// architecture's own prefill, and its last result is the one returned.
pub fn chunked_prefill<F>(
    ids: &[u32],
    from: usize,
    progress: &mut crate::progress::Progress,
    mut run: F,
) -> Result<Option<hoshino_kernels::backend::Tensor<1>>, String>
where
    F: FnMut(&[u32]) -> Result<Option<hoshino_kernels::backend::Tensor<1>>, String>,
{
    if from >= ids.len() {
        return Ok(None);
    }
    let mut upto = (from + PREFILL_CHUNK).min(ids.len());
    loop {
        let last = run(&ids[..upto])?;
        if last.is_none() {
            return Ok(None);
        }
        progress.step(upto);
        if upto == ids.len() {
            return Ok(last);
        }
        upto = (upto + PREFILL_CHUNK).min(ids.len());
    }
}

/// Construct a [`ModelArch`] from a parsed GGUF. Shared by the CLI and benches.
pub fn load_arch(
    gguf: &hoshino_gguf::GgufFile,
    family: &str,
    ctx: usize,
    cfg: &crate::TrunkConfig,
) -> Result<Box<dyn ModelArch>, String> {
    preflight(gguf, family)?;
    match family {
        "qwen35" => {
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
        "gemma4" => {
            let eos_id = gguf
                .eos_id()
                .ok_or("GGUF is missing tokenizer.ggml.eos_token_id")?;
            let mut arch = Gemma4Arch::new(gguf, eos_id)?;
            arch.setup(gguf, ctx)?;
            Ok(Box::new(arch))
        }
        // `preflight` already rejected everything outside these five.
        _ => unreachable!("preflight accepts only the five loaders"),
    }
}

/// The header-only part of [`load_arch`]: can this GGUF be loaded at all?
///
/// The server asks before it evicts a resident model, so a typo in a model id
/// does not cost a healthy model its place in VRAM.
pub fn preflight(gguf: &hoshino_gguf::GgufFile, family: &str) -> Result<(), String> {
    match family {
        "qwen35" => hoshino_gguf::validate_qwen35_q4_k_m(gguf),
        "lfm3" | "dory2" | "qwen4exp" | "gemma4" => Ok(()),
        other => match planned(other) {
            Some(arch) => Err(arch.unimplemented()),
            None => Err(format!(
                "unsupported model architecture '{other}', expected qwen35, lfm3, dory2, qwen4exp or gemma4"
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
    /// Emitted tokens in order. Log probabilities ride along, so there is no
    /// second list to keep index-aligned with this one.
    pub tokens: Vec<Token>,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms_per_tok: f64,
    pub decode_tok_s: f64,
    pub counters: Counters,
    /// Prompt tokens restored from the prefix cache before prefill ran.
    /// Zero when the cache is off or the prompt is shorter than one grid step.
    pub prefix_cached: usize,
    pub vram_peak_mb: f64,
    pub stop_reason: StopReason,
}

/// One generated token. The log probabilities it came with are part of it, so
/// a caller cannot walk the ids and the probabilities out of step.
#[derive(Debug, Clone)]
pub struct Token {
    pub id: u32,
    /// `None` unless the request asked for logprobs, because reporting them
    /// needs the logits on the host, which costs a device sync per token.
    pub logprob: Option<crate::sample::TokenLogprob>,
}

impl Token {
    /// An emitted token with the probabilities its step implied. An arch that
    /// took the greedy path, or that resumed from a cached prefix, passes empty
    /// `logits`; a `top` of zero records nothing either way.
    pub fn emitted(id: u32, logits: &[f32], top: usize) -> Self {
        Self {
            id,
            logprob: (top > 0 && !logits.is_empty())
                .then(|| crate::sample::token_logprob(logits, id, top)),
        }
    }

    /// A token from an arch that has no logprob plumbing at all.
    pub fn plain(id: u32) -> Self {
        Self { id, logprob: None }
    }
}

/// Bookkeeping an arch may or may not keep. Every counter starts at zero and
/// means "not counted here" when it stays there.
#[derive(Debug, Clone, Copy, Default)]
pub struct Counters {
    pub kv_ops: u64,
    pub sampler_calls: u64,
    /// Routed-expert slice lookups during the run, and how many found the
    /// slice already uploaded. Both zero for an arch that does not cache them.
    pub expert_lookups: u64,
    pub expert_hits: u64,
}

impl GenReport {
    /// A report with every field at its empty value. Arch backends spread this
    /// (`..GenReport::new(prompt_tokens)`) so adding a field later does not
    /// touch all four of them.
    pub fn new(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            tokens: Vec::new(),
            prefill_ms: 0.0,
            prefill_tok_s: 0.0,
            decode_ms_per_tok: 0.0,
            decode_tok_s: 0.0,
            counters: Counters::default(),
            prefix_cached: 0,
            vram_peak_mb: 0.0,
            stop_reason: StopReason::Cancelled,
        }
    }

    /// Empty report for a generation cancelled before it produced a token.
    pub fn cancelled(prompt_tokens: usize) -> Self {
        Self::new(prompt_tokens)
    }

    /// Token ids in emission order.
    pub fn generated(&self) -> Vec<u32> {
        self.tokens.iter().map(|t| t.id).collect()
    }

    pub fn gen_tokens(&self) -> usize {
        self.tokens.len()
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

    /// Drop the resident prompt state so the next `generate` starts cold.
    ///
    /// A model keeps the tokens and KV of its last call so a continuation can
    /// skip the shared prefix; benchmarks and single-shot runs want none of
    /// that. The default keeps the state.
    fn reset_state(&mut self) {}
}
