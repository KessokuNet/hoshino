pub mod arch;
pub mod buffer;

pub use arch::{Gemma4Arch, GenReport, ModelArch, Qwen35Arch};
pub use buffer::{plan_within_budget, AllocationLedger, BufferPlan};
