pub mod arch;
pub mod buffer;
pub mod expert;
pub mod experts;
pub mod kv;
pub mod prefix;
mod resident;
pub mod sample;
pub mod tracing_init;
pub use tracing_init::init_tracing;

pub use arch::{
    Dory2Arch, Gemma4Arch, GenReport, Lfm3Arch, ModelArch, PLANNED, Planned, Qwen4expArch,
    Qwen35Arch, StopReason, load_arch, planned,
};
pub use buffer::{AllocationLedger, BufferPlan, plan_within_budget};
pub use expert::{ExpertKey, ExpertPool};
pub use sample::{GenerateOptions, SampleParams, Sampler};

/// Runtime sizing knobs for a model load, set from the CLI (`--cpu-expert-
/// layers`, `--arena-bytes`, `--kv-vram-bytes`).
#[derive(Debug, Clone, Copy)]
pub struct TrunkConfig {
    /// First N trunk layers compute routed experts on the host from mapped
    /// pages; 0 keeps every layer on the device.
    pub cpu_expert_layers: usize,
    /// Total expert-arena budget in bytes, split across <=256 MiB chunks.
    pub arena_bytes: usize,
    /// Paged KV cache VRAM budget in bytes across all attention layers.
    pub kv_vram_bytes: usize,
}

impl Default for TrunkConfig {
    fn default() -> Self {
        Self {
            cpu_expert_layers: 0,
            arena_bytes: 2 << 30,
            kv_vram_bytes: 64 << 20,
        }
    }
}
