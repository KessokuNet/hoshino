pub mod arch;
pub mod buffer;

pub use arch::{Gemma4Arch, GenReport, ModelArch, Qwen35Arch, StopReason};
pub use buffer::{AllocationLedger, BufferPlan, plan_within_budget};
