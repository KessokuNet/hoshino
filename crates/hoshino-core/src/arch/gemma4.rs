//! Gemma4 stub: the milestone-1 scope has no Gemma work, so this module is
//! only a placeholder for future archs.

use crate::ModelArch;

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
    ) -> Result<crate::GenReport, String> {
        Err("gemma4 arch is not implemented in milestone 1".into())
    }
}
