//! Gemma4 stub. The reason it does not generate lives with the other planned
//! architectures in [`super::plan`].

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
        Err(super::planned("gemma4")
            .expect("gemma4 is a planned architecture")
            .unimplemented())
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
        _on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<crate::GenReport, String> {
        self.generate(prompt_ids, max_tokens, quiet)
    }
}
