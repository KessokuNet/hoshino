//! Gemma4 stub: the milestone-1 scope has no Gemma work, so the arch crate
//! exists only as a placeholder module for future archs.

use hoshino_core::ModelArch;

pub struct Gemma4Arch;

impl Gemma4Arch {
    pub fn new() -> Self {
        Self
    }
}

impl Default for Gemma4Arch {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelArch for Gemma4Arch {
    fn name(&self) -> &'static str {
        "gemma4"
    }

    fn n_layers(&self) -> usize {
        0
    }

    fn generate(
        &mut self,
        _prompt_ids: &[u32],
        _max_tokens: usize,
        _quiet: bool,
    ) -> Result<hoshino_core::GenReport, String> {
        Err("gemma4 arch is not implemented in milestone 1".into())
    }
}
