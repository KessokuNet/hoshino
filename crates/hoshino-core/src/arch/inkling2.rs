//! Inkling-2-Mini: a looped MoE trunk with relative positions.
//!
//! The graph is llama.cpp's `inkling2_loop` (`src/models/inkling2.cpp` and
//! `inkling2-loop.cpp`). What makes it unusual, and what this module exists to
//! carry:
//!
//! - **No RoPE.** Positions enter through a learned relative bias: sixteen
//!   distance vectors per head, each projected from the hidden state and added
//!   to the attention scores by the distance between key and query.
//! - **One trunk, run three times.** Layers `6..18` execute three times. Each
//!   visit keeps its own KV cache and convolution ring, its own cache slot,
//!   and receives a message mixed from the earlier visit's block outputs by
//!   four small low-rank controllers (Q, K, V, FFN).
//! - **Depth attention.** Every sixth layer starts a new residual stream;
//!   layers inside a block, the FFN input and the output each attend over the
//!   stream starts with a learned query, so information moves across depth
//!   without a residual path.
//! - **Short convolutions.** Four taps with a residual, and on the full
//!   attention layers the K and V taps are input dependent.
//!
//! This module starts with the metadata and the visit schedule; the graph
//! follows.

use hoshino_gguf::{GgufFile, metadata_bool_array, metadata_f32, metadata_u32_array, metadata_u64};

/// Physical layers the file stores. Visits exceed this when the loop runs.
pub struct Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// One entry per physical layer: heads, KV heads, and whether the layer
    /// uses sliding-window attention rather than full attention.
    pub n_head: Vec<u32>,
    pub n_head_kv: Vec<u32>,
    pub is_swa: Vec<bool>,
    pub n_embd_head: usize,
    pub n_swa: usize,
    /// Relative bias: `n_relative` distance buckets over `n_relative_extent`
    /// positions, clipped by `f_relative_clip`.
    pub n_relative: usize,
    pub n_relative_extent: usize,
    pub f_relative_clip: f32,
    pub n_conv: usize,
    pub attn_res_block: usize,
    pub f_norm_rms_eps: f32,
    pub f_qk_clip: f32,
    pub n_log_scale_floor: usize,
    pub f_log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub f_final_logit_softcapping: f32,
    pub n_vocab: usize,
    pub n_vocab_unpadded: usize,
    /// The loop core: `[loop_start, loop_end)` visited `loop_count` times.
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
}

impl Hparams {
    /// Read and check the header. The checks are llama.cpp's: a silently
    /// wrong loop range produces a model that runs and answers nonsense.
    pub fn read(file: &GgufFile) -> Result<Self, String> {
        let metadata = &file.metadata;
        let bad = |key: &str| format!("GGUF is missing {key}");

        let n_layer = metadata_u64(metadata, "inkling2_loop.block_count")
            .ok_or_else(|| bad("inkling2_loop.block_count"))? as usize;
        let n_embd = metadata_u64(metadata, "inkling2_loop.embedding_length")
            .ok_or_else(|| bad("inkling2_loop.embedding_length"))? as usize;

        let n_head = metadata_u32_array(metadata, "inkling2_loop.attention.head_count")
            .ok_or_else(|| bad("inkling2_loop.attention.head_count"))?;
        let n_head_kv = metadata_u32_array(metadata, "inkling2_loop.attention.head_count_kv")
            .ok_or_else(|| bad("inkling2_loop.attention.head_count_kv"))?;
        let is_swa =
            metadata_bool_array(metadata, "inkling2_loop.attention.sliding_window_pattern")
                .ok_or_else(|| bad("inkling2_loop.attention.sliding_window_pattern"))?;
        if n_head.len() != n_layer || n_head_kv.len() != n_layer || is_swa.len() != n_layer {
            return Err(format!(
                "inkling2: per-layer arrays cover {} / {} / {} layers, the file has {n_layer}",
                n_head.len(),
                n_head_kv.len(),
                is_swa.len()
            ));
        }

        let hp = Self {
            n_layer,
            n_embd,
            n_ff_exp: metadata_u64(metadata, "inkling2_loop.expert_feed_forward_length")
                .ok_or_else(|| bad("inkling2_loop.expert_feed_forward_length"))?
                as usize,
            n_expert: metadata_u64(metadata, "inkling2_loop.expert_count")
                .ok_or_else(|| bad("inkling2_loop.expert_count"))? as usize,
            n_expert_used: metadata_u64(metadata, "inkling2_loop.expert_used_count")
                .ok_or_else(|| bad("inkling2_loop.expert_used_count"))?
                as usize,
            n_head,
            n_head_kv,
            is_swa,
            n_embd_head: metadata_u64(metadata, "inkling2_loop.attention.key_length")
                .ok_or_else(|| bad("inkling2_loop.attention.key_length"))?
                as usize,
            n_swa: metadata_u64(metadata, "inkling2_loop.attention.sliding_window")
                .ok_or_else(|| bad("inkling2_loop.attention.sliding_window"))?
                as usize,
            n_relative: metadata_u64(metadata, "inkling2_loop.attention.relative_length")
                .ok_or_else(|| bad("inkling2_loop.attention.relative_length"))?
                as usize,
            n_relative_extent: metadata_u64(metadata, "inkling2_loop.attention.relative_extent")
                .ok_or_else(|| bad("inkling2_loop.attention.relative_extent"))?
                as usize,
            f_relative_clip: metadata_f32(metadata, "inkling2_loop.attention.relative_clip")
                .ok_or_else(|| bad("inkling2_loop.attention.relative_clip"))?,
            n_conv: metadata_u64(metadata, "inkling2_loop.shortconv.l_cache")
                .ok_or_else(|| bad("inkling2_loop.shortconv.l_cache"))?
                as usize,
            attn_res_block: metadata_u64(metadata, "inkling2_loop.attn_res.block_size")
                .ok_or_else(|| bad("inkling2_loop.attn_res.block_size"))?
                as usize,
            f_norm_rms_eps: metadata_f32(
                metadata,
                "inkling2_loop.attention.layer_norm_rms_epsilon",
            )
            .ok_or_else(|| bad("inkling2_loop.attention.layer_norm_rms_epsilon"))?,
            f_qk_clip: metadata_f32(metadata, "inkling2_loop.attention.qk_clip")
                .ok_or_else(|| bad("inkling2_loop.attention.qk_clip"))?,
            n_log_scale_floor: metadata_u64(metadata, "inkling2_loop.attention.log_scale_floor")
                .ok_or_else(|| bad("inkling2_loop.attention.log_scale_floor"))?
                as usize,
            f_log_scale_alpha: metadata_f32(metadata, "inkling2_loop.attention.log_scale_alpha")
                .ok_or_else(|| bad("inkling2_loop.attention.log_scale_alpha"))?,
            situ_beta: metadata_f32(metadata, "inkling2_loop.activation.situ_beta")
                .ok_or_else(|| bad("inkling2_loop.activation.situ_beta"))?,
            situ_linear_beta: metadata_f32(metadata, "inkling2_loop.activation.situ_linear_beta")
                .ok_or_else(|| bad("inkling2_loop.activation.situ_linear_beta"))?,
            expert_weights_scale: metadata_f32(metadata, "inkling2_loop.expert_weights_scale")
                .unwrap_or(1.0),
            f_final_logit_softcapping: metadata_f32(
                metadata,
                "inkling2_loop.final_logit_softcapping",
            )
            .unwrap_or(0.0),
            n_vocab: metadata_u64(metadata, "inkling2_loop.vocab_size")
                .ok_or_else(|| bad("inkling2_loop.vocab_size"))? as usize,
            n_vocab_unpadded: metadata_u64(metadata, "inkling2_loop.vocab_size_unpadded")
                .ok_or_else(|| bad("inkling2_loop.vocab_size_unpadded"))?
                as usize,
            loop_start: metadata_u64(metadata, "inkling2_loop.loop.start")
                .ok_or_else(|| bad("inkling2_loop.loop.start"))? as usize,
            loop_end: metadata_u64(metadata, "inkling2_loop.loop.end")
                .ok_or_else(|| bad("inkling2_loop.loop.end"))? as usize,
            loop_count: metadata_u64(metadata, "inkling2_loop.loop.count")
                .ok_or_else(|| bad("inkling2_loop.loop.count"))? as usize,
            loop_gate_rank: metadata_u64(metadata, "inkling2_loop.loop.gate_rank")
                .ok_or_else(|| bad("inkling2_loop.loop.gate_rank"))?
                as usize,
        };
        hp.validate()?;
        Ok(hp)
    }

    fn validate(&self) -> Result<(), String> {
        let core = self.loop_start..self.loop_end;
        let block = self.attn_res_block;
        if self.loop_count < 2
            || self.loop_gate_rank == 0
            || self.loop_start == 0
            || self.loop_start >= self.loop_end
            || self.loop_end > self.n_layer
            || self.loop_start % block != 0
            || self.loop_end % block != 0
        {
            return Err(format!(
                "inkling2: invalid loop core [{}, {}) with block size {} for {} layers",
                self.loop_start, self.loop_end, block, self.n_layer
            ));
        }
        if !core.contains(&self.loop_end.saturating_sub(1)) {
            return Err("inkling2: loop core is empty".into());
        }
        if self.n_relative == 0
            || self.n_relative_extent == 0
            || self.n_swa == 0
            || block == 0
            || self.n_log_scale_floor == 0
            || !(2..=64).contains(&self.n_conv)
        {
            return Err("inkling2: invalid relative, window, block or convolution size".into());
        }
        if self.n_vocab_unpadded == 0 || self.n_vocab_unpadded > self.n_vocab {
            return Err(format!(
                "inkling2: vocabulary {} outside the padded width {}",
                self.n_vocab_unpadded, self.n_vocab
            ));
        }
        for value in [
            self.f_norm_rms_eps,
            self.f_qk_clip,
            self.f_relative_clip,
            self.situ_beta,
            self.situ_linear_beta,
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(
                    "inkling2: normalization and scaling constants must be positive".into(),
                );
            }
        }
        if !self.f_log_scale_alpha.is_finite() || self.f_log_scale_alpha < 0.0 {
            return Err("inkling2: invalid log-scale alpha".into());
        }
        for (il, (&heads, &kv)) in self.n_head.iter().zip(&self.n_head_kv).enumerate() {
            if kv == 0 || heads == 0 || heads % kv != 0 {
                return Err(format!(
                    "inkling2: layer {il} has {heads} heads over {kv} KV heads"
                ));
            }
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_expert {
            return Err(format!(
                "inkling2: {} experts used out of {}",
                self.n_expert_used, self.n_expert
            ));
        }
        Ok(())
    }

    /// Cache slots: the physical layers plus one extra slot per extra visit of
    /// the core. Each slot owns a KV cache and a convolution ring.
    pub fn n_visit(&self) -> usize {
        self.n_layer + (self.loop_count - 1) * (self.loop_end - self.loop_start)
    }

    /// The physical layer a cache slot runs. Slots before `n_layer` are the
    /// straight pass; later ones wrap inside the core.
    pub fn layer_phys(&self, slot: usize) -> usize {
        if slot < self.n_layer {
            slot
        } else {
            self.loop_start + (slot - self.n_layer) % (self.loop_end - self.loop_start)
        }
    }

    /// The slot a core layer uses on its `pass`th visit. Pass zero is the
    /// straight pass through the physical layers.
    pub fn core_slot(&self, phys: usize, pass: usize) -> usize {
        if pass == 0 {
            phys
        } else {
            self.n_layer + (pass - 1) * (self.loop_end - self.loop_start) + (phys - self.loop_start)
        }
    }

    /// Execution order: the prelude, every pass of the core, then the
    /// postlude. The postlude runs once, after the last pass, even though its
    /// slots sit between the prelude and the core slots.
    pub fn schedule(&self) -> Vec<Visit> {
        let mut out = Vec::with_capacity(self.n_visit());
        for phys in 0..self.loop_start {
            out.push(Visit {
                slot: phys,
                phys,
                pass: 0,
            });
        }
        for pass in 0..self.loop_count {
            for phys in self.loop_start..self.loop_end {
                out.push(Visit {
                    slot: self.core_slot(phys, pass),
                    phys,
                    pass,
                });
            }
        }
        for phys in self.loop_end..self.n_layer {
            out.push(Visit {
                slot: phys,
                phys,
                pass: 0,
            });
        }
        out
    }

    pub fn n_embd_k_gqa(&self, phys: usize) -> usize {
        self.n_head_kv[phys] as usize * self.n_embd_head
    }

    /// Convolution-ring channels: K, V, the attention output and the FFN
    /// output of the widest layer share one ring.
    pub fn sconv_channels(&self) -> usize {
        (0..self.n_layer)
            .map(|il| 2 * self.n_embd_k_gqa(il) + 2 * self.n_embd)
            .max()
            .unwrap_or(0)
    }
}

/// One layer execution: which weights, which cache slot, and which pass of the
/// core. The slot indexes the KV cache and the convolution ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    pub slot: usize,
    pub phys: usize,
    pub pass: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn local_model() -> Option<GgufFile> {
        let path = PathBuf::from(std::env::var("HOSHINO_INKLING2_GGUF").ok()?);
        if !path.is_file() {
            return None;
        }
        hoshino_gguf::open_gguf(&path).ok()
    }

    #[test]
    fn header_matches_the_published_layout() {
        let Some(file) = local_model() else {
            eprintln!("skipping: HOSHINO_INKLING2_GGUF absent");
            return;
        };
        let hp = Hparams::read(&file).expect("hparams");
        assert_eq!(hp.n_layer, 24);
        assert_eq!(hp.n_embd, 2304);
        assert_eq!(hp.n_embd_head, 128);
        assert_eq!(hp.n_expert, 128);
        assert_eq!(hp.n_expert_used, 8);
        assert_eq!((hp.loop_start, hp.loop_end, hp.loop_count), (6, 18, 3));
        assert_eq!(hp.n_conv, 4);
        assert_eq!(hp.attn_res_block, 6);
        // 24 layers, the core visited three times instead of once.
        assert_eq!(hp.n_visit(), 24 + 2 * 12);
        assert_eq!(hp.sconv_channels(), 2 * 1024 + 2 * 2304);
        // Full attention every sixth layer, at the block boundary.
        let full: Vec<usize> = (0..24).filter(|&il| !hp.is_swa[il]).collect();
        assert_eq!(full, vec![5, 11, 17, 23]);
    }

    #[test]
    fn schedule_runs_prelude_core_passes_then_postlude() {
        let Some(file) = local_model() else {
            eprintln!("skipping: HOSHINO_INKLING2_GGUF absent");
            return;
        };
        let hp = Hparams::read(&file).expect("hparams");
        let plan = hp.schedule();
        assert_eq!(plan.len(), hp.n_visit());
        assert_eq!(plan.len(), 48);
        let phys: Vec<usize> = plan.iter().map(|v| v.phys).collect();
        let mut want = Vec::new();
        want.extend(0..6);
        want.extend(std::iter::repeat_n(6..18, 3).flatten());
        want.extend(18..24);
        assert_eq!(phys, want);
        // Slots cover every cache slot exactly once, and a slot always runs the
        // same weights.
        let mut slots: Vec<usize> = plan.iter().map(|v| v.slot).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<_>>());
        for v in &plan {
            assert_eq!(hp.layer_phys(v.slot), v.phys);
        }
        // The passes of a core layer differ only in slot.
        assert_eq!(hp.core_slot(6, 0), 6);
        assert_eq!(hp.core_slot(6, 1), 24);
        assert_eq!(hp.core_slot(6, 2), 36);
    }
}
