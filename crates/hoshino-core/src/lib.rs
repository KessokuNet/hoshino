pub mod arch;
pub mod buffer;
pub mod expert;
pub mod experts;
pub mod kv;
pub mod prefix;
pub mod progress;
mod resident;
pub mod sample;
pub mod span_time;
pub mod stepped;
pub mod tracing_init;
pub use tracing_init::init_tracing;

pub use arch::{
    Counters, Dory2Arch, DoryKvMode, Gemma4Arch, GenReport, Lfm3Arch, ModelArch, PLANNED, Planned,
    Qwen4expArch, Qwen35Arch, StopReason, Token, load_arch, planned, preflight,
};
pub use buffer::{AllocationLedger, BufferPlan, plan_within_budget};
pub use expert::{ExpertKey, ExpertPool};
pub use sample::{GenerateOptions, SampleParams, Sampler};

/// Runtime knobs for a model load, set from the CLI (`--cpu-expert-layers`,
/// `--arena-bytes`, `--kv-vram-bytes`, and the prefix/dory flags).
#[derive(Debug, Clone)]
pub struct TrunkConfig {
    /// First N trunk layers compute routed experts on the host from mapped
    /// pages; 0 keeps every layer on the device.
    pub cpu_expert_layers: usize,
    /// Total expert-arena budget in bytes, split across <=256 MiB chunks.
    pub arena_bytes: usize,
    /// Paged KV cache VRAM budget in bytes across all attention layers.
    pub kv_vram_bytes: usize,
    /// Leading KV positions kept on the device; `None` keeps the whole context.
    pub kv_gpu_ctx: Option<usize>,
    /// dory2 recurrent loop count override; `None` uses the GGUF value.
    pub dory_loops: Option<usize>,
    /// dory2 recurrent KV cache mode; `None` uses the GGUF value.
    pub dory_kv: Option<DoryKvMode>,
    /// Prefix cache store configuration (off when `dir` is `None`).
    pub prefix: prefix::PrefixConfig,
}

impl Default for TrunkConfig {
    fn default() -> Self {
        Self {
            cpu_expert_layers: 0,
            arena_bytes: 2 << 30,
            kv_vram_bytes: 64 << 20,
            kv_gpu_ctx: None,
            dory_loops: None,
            dory_kv: None,
            prefix: prefix::PrefixConfig::default(),
        }
    }
}
