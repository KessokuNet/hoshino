//! One qwen4exp token.
//!
//! A trunk block is the reference's graph, in its order: the residual is `hc`
//! copies of the hidden vector, each sublayer mixes it down to one vector,
//! runs, and scatters its output back. The mix, a recurrent layer's gated
//! DeltaNet and the FFN run on the device. A full-attention layer's projections
//! and head norm run on the device, as do the indexer's query and key. The
//! partial RoPE, the pool scores and the masked dots stay on the host. The
//! output head's two halves are dotted on the device. The routed experts stay
//! mapped and are hinted before the step reads the first of them.
//!
//! The per-layer n-gram embedding runs on the layers that carry one, before
//! that layer's mix: a hash of the token window gathers rows of
//! `per_layer_token_embd`, and the gated value plus a dilated depthwise conv
//! are added onto the residual. A full-attention layer with a compress ratio
//! scores its indexer key-pools and attends the top pools plus the incomplete
//! tail; under the budget that is every cached token.

use crate::arch::delta::{
    GateAct, GdnDevState, GdnState, GdnWeights, gdn_block_tensor, gdn_prefill,
};
use crate::arch::dense::{Dense, DenseCache};
use crate::arch::hc::{HcMix, combine_tensor, mix_tensor, mix_tensor_batch};
use crate::arch::head::{DeviceHead, Head};
use crate::arch::moe::{
    ExpertArena, MoeBanks, MoeWeights, cached_weight, moe_ffn, moe_ffn_device, moe_ffn_prefill,
    moe_ffn_prefill_cpu, moe_ffn_prefill_host,
};
use crate::arch::ple::Ple;
use crate::arch::qwen4exp::Hparams;
use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::dequant_row;

/// The recurrent state of one sequence: one DeltaNet state per recurrent
/// layer, and the k/v cache of the full-attention layers, token-major.
/// Tokens in one KV page. A page is the unit the block table addresses.
const PAGE_TOKENS: usize = 16;
/// Hot pages kept before the oldest moves to the host spill list. 256 pages
/// is 4096 tokens; past that the score still reads the spilled pages, but
/// they are no longer in the hot list a device kernel would keep resident.
const HOT_PAGES: usize = 256;

/// Where a logical page lives. The slot is an index into that list.
enum PageLoc {
    Hot(usize),
    Spill(usize),
}

/// One attention layer's keys and values.
///
/// Host pages are the fallback path (indexer keep-sets and the parity test)
/// and the snapshot mirror; the device path stores the same sequence in
/// [`crate::kv::PagedKv`] blocks addressed by a block table (arXiv:2309.06180).
/// `dev` is created on first device-path use; `tokens` is the sequence
/// length on whichever path is active.
struct KvCache {
    row: usize,
    page_tokens: usize,
    hot_budget: usize,
    hot_k: Vec<Option<Vec<f32>>>,
    hot_v: Vec<Option<Vec<f32>>>,
    spill_k: Vec<Vec<f32>>,
    spill_v: Vec<Vec<f32>>,
    table: Vec<PageLoc>,
    live_hot: usize,
    tokens: usize,
    dev: Option<crate::kv::PagedKv>,
    kv_vram_bytes: usize,
}

impl KvCache {
    fn new(row: usize) -> Self {
        Self::with_budget(row, PAGE_TOKENS, HOT_PAGES)
    }

    fn new_with_budget(row: usize, kv_vram_bytes: usize) -> Self {
        let mut c = Self::with_budget(row, PAGE_TOKENS, HOT_PAGES);
        c.kv_vram_bytes = kv_vram_bytes;
        c
    }

    fn with_budget(row: usize, page_tokens: usize, hot_budget: usize) -> Self {
        Self {
            row,
            page_tokens: page_tokens.max(1),
            hot_budget: hot_budget.max(1),
            hot_k: Vec::new(),
            hot_v: Vec::new(),
            spill_k: Vec::new(),
            spill_v: Vec::new(),
            table: Vec::new(),
            live_hot: 0,
            tokens: 0,
            dev: None,
            kv_vram_bytes: 64 << 20,
        }
    }

    fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    fn tokens(&self) -> usize {
        self.tokens
    }

    fn spilled_pages(&self) -> usize {
        self.spill_k.len()
    }

    fn clear(&mut self) {
        self.hot_k.clear();
        self.hot_v.clear();
        self.spill_k.clear();
        self.spill_v.clear();
        self.table.clear();
        self.live_hot = 0;
        self.tokens = 0;
        if let Some(dev) = &mut self.dev {
            dev.clear();
        }
    }

    fn push(&mut self, k: &[f32], v: &[f32]) {
        if self.tokens.is_multiple_of(self.page_tokens) {
            if self.live_hot == self.hot_budget {
                self.spill_oldest();
            }
            let page = self.page_tokens * self.row;
            self.hot_k.push(Some(vec![0.0; page]));
            self.hot_v.push(Some(vec![0.0; page]));
            self.table.push(PageLoc::Hot(self.hot_k.len() - 1));
            self.live_hot += 1;
        }
        let off = self.tokens % self.page_tokens;
        let PageLoc::Hot(slot) = *self.table.last().expect("a push opens a page") else {
            unreachable!("the page being written is hot");
        };
        let base = off * self.row;
        self.hot_k[slot].as_mut().expect("hot page")[base..base + self.row].copy_from_slice(k);
        self.hot_v[slot].as_mut().expect("hot page")[base..base + self.row].copy_from_slice(v);
        self.tokens += 1;
    }

    fn spill_oldest(&mut self) {
        let logical = self
            .table
            .iter()
            .position(|loc| matches!(loc, PageLoc::Hot(_)))
            .expect("a full hot list has a page to spill");
        let PageLoc::Hot(slot) = self.table[logical] else {
            unreachable!("the position is a hot page");
        };
        let k = self.hot_k[slot].take().expect("hot page");
        let v = self.hot_v[slot].take().expect("hot page");
        self.spill_k.push(k);
        self.spill_v.push(v);
        self.table[logical] = PageLoc::Spill(self.spill_k.len() - 1);
        self.live_hot -= 1;
    }

    fn k_at(&self, token: usize, lane: usize) -> f32 {
        self.at(&self.hot_k, &self.spill_k, token, lane)
    }

    fn v_at(&self, token: usize, lane: usize) -> f32 {
        self.at(&self.hot_v, &self.spill_v, token, lane)
    }

    fn at(&self, hot: &[Option<Vec<f32>>], spill: &[Vec<f32>], token: usize, lane: usize) -> f32 {
        let block = token / self.page_tokens;
        let off = token % self.page_tokens;
        let base = off * self.row + lane;
        match self.table[block] {
            PageLoc::Hot(slot) => hot[slot].as_ref().expect("hot page")[base],
            PageLoc::Spill(slot) => spill[slot][base],
        }
    }

    /// Host pages flattened to token-major rows (the fallback path's view).
    fn flat_host(&self) -> (Vec<f32>, Vec<f32>) {
        let mut k = Vec::with_capacity(self.tokens * self.row);
        let mut v = Vec::with_capacity(self.tokens * self.row);
        for t in 0..self.tokens {
            for lane in 0..self.row {
                k.push(self.k_at(t, lane));
                v.push(self.v_at(t, lane));
            }
        }
        (k, v)
    }

    /// Token-major rows, spilled pages included. The prefix snapshot stores
    /// this, not the block table. When the device store is the active path,
    /// read it back in logical order through its block table.
    fn flat(&self) -> (Vec<f32>, Vec<f32>) {
        if let Some(dev) = &self.dev {
            if dev.tokens() > 0 {
                if let Ok((k, v)) = dev.flatten() {
                    return (k, v);
                }
            }
        }
        self.flat_host()
    }

    fn load_flat(&mut self, k: &[f32], v: &[f32]) {
        if let Some(dev) = &mut self.dev {
            if dev.load_flat(k, v).is_ok() {
                self.hot_k.clear();
                self.hot_v.clear();
                self.spill_k.clear();
                self.spill_v.clear();
                self.table.clear();
                self.live_hot = 0;
                self.tokens = k.len() / self.row;
                return;
            }
        }
        let page = self.page_tokens;
        let budget = self.hot_budget;
        let row = self.row;
        self.clear();
        let tokens = k.len() / row;
        for t in 0..tokens {
            let start = t * row;
            self.push(&k[start..start + row], &v[start..start + row]);
        }
        debug_assert_eq!(self.page_tokens, page);
        debug_assert_eq!(self.hot_budget, budget);
    }
}

pub struct TrunkState {
    gdn: Vec<Option<GdnDevState>>,
    /// Paged keys and values, one cache per trunk layer. Recurrent layers
    /// stay empty.
    kv: Vec<KvCache>,
    /// Tokens already stepped, oldest first. The PLE hash reads the tail.
    tokens: Vec<u32>,
    /// Conv history of each trunk layer's PLE, oldest step first. Empty where
    /// the layer has none.
    ple: Vec<Vec<f32>>,
    /// Raw indexer keys, `[tokens, indexer_dim]`, one entry per trunk layer.
    /// Pooling, the norm and RoPE happen when the pool is scored, so the
    /// stored key has none of them. Empty where the layer does not pool.
    idx_k: Vec<Vec<f32>>,
    /// Raw indexer keys kept on the device while every token is attended (no
    /// per-layer readback); materialized into `idx_k` once scoring starts.
    idx_k_dev: Vec<Option<backend::Tensor<1>>>,
    /// Position each raw indexer key was written at. A pool rotates at its
    /// first member's position.
    idx_pos: Vec<Vec<usize>>,
}

impl TrunkState {
    /// A fresh state: every recurrent layer at zero, every attention cache
    /// empty.
    pub fn new(model: &Trunk) -> Self {
        Self {
            gdn: model
                .gdn
                .iter()
                .map(|w| w.as_ref().map(GdnDevState::new))
                .collect(),
            kv: (0..model.hp.trunk_layers())
                .map(|_| KvCache::new_with_budget(model.hp.kv_rows(), model.kv_vram_bytes))
                .collect(),
            tokens: Vec::new(),
            idx_k: vec![Vec::new(); model.hp.trunk_layers()],
            idx_k_dev: (0..model.hp.trunk_layers()).map(|_| None).collect(),
            idx_pos: vec![Vec::new(); model.hp.trunk_layers()],
            ple: model
                .ple
                .iter()
                .map(|layer| {
                    layer
                        .as_ref()
                        .map(|ple| vec![0.0; ple.history_elems()])
                        .unwrap_or_default()
                })
                .collect(),
        }
    }

    /// Drop the cached keys and values. The DeltaNet state is left alone: it
    /// carries the sequence, and clearing it is a new sequence.
    pub fn clear_cache(&mut self) {
        for cache in &mut self.kv {
            cache.clear();
        }
        for cache in &mut self.idx_k {
            cache.clear();
        }
        for dev in &mut self.idx_k_dev {
            *dev = None;
        }
        for pos in &mut self.idx_pos {
            pos.clear();
        }
    }
}

/// One full-attention layer's projections, dequantized to f32.
struct AttnWeights {
    /// `[2 * q_rows, n_embd]`: query and gate interleaved per head, the gate
    /// rows starting one `head_dim` in.
    q_gate: Dense,
    /// `[kv_rows, n_embd]` each.
    k: Dense,
    v: Dense,
    /// `[n_embd, q_rows]`.
    out: Dense,
    /// `[head_dim]` each, the RMS gamma of the query and key norm.
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// The token-embedding table, read straight from the mapped GGUF: one row
/// dequantized per token instead of holding the whole vocabulary in f32
/// (~2 GB for this model) in host RAM.
struct EmbTable {
    map: hoshino_gguf::loader::Mapped,
    kind: u32,
    row_bytes: usize,
    n_embd: usize,
}

impl EmbTable {
    fn open(file: &GgufFile, hp: &Hparams) -> Result<Self, String> {
        let info = file
            .tensor("token_embd.weight")
            .ok_or("token_embd.weight not found")?;
        let row_bytes = hoshino_num::row_bytes(info.kind, hp.n_embd).ok_or_else(|| {
            format!(
                "token_embd kind {} cannot pack {}-wide rows",
                info.kind, hp.n_embd
            )
        })?;
        Ok(Self {
            map: file.map_at(info.offset, info.size)?,
            kind: info.kind,
            row_bytes,
            n_embd: hp.n_embd,
        })
    }

    fn row(&self, token: usize) -> Result<Vec<f32>, String> {
        let bytes = self.map.as_slice();
        let start = token * self.row_bytes;
        let row = bytes
            .get(start..start + self.row_bytes)
            .ok_or_else(|| format!("token {token} is outside the mapped embedding table"))?;
        dequant_row(self.kind, row, self.n_embd)
    }
}

/// The weights one token step reads, minus the routed experts, which stay
/// mapped in [`Trunk::banks`].
pub struct Trunk {
    hp: Hparams,
    /// `[n_vocab, n_embd]`, row per token, read from the mapped file.
    emb: EmbTable,
    /// Per trunk layer, `None` on a full-attention layer.
    gdn: Vec<Option<GdnWeights>>,
    attn: Vec<Option<AttnWeights>>,
    hc_attn: Vec<HcMix>,
    hc_ffn: Vec<HcMix>,
    moe: Vec<MoeWeights>,
    banks: Vec<MoeBanks>,
    /// `Some` on the single layer that carries the per-layer embedding.
    ple: Vec<Option<Ple>>,
    /// `Some` on a full-attention layer whose compress ratio pools keys.
    indexer: Vec<Option<IndexerWeights>>,
    head_mix: HcMix,
    head: Head,
    head_dev: DeviceHead,
    dense: DenseCache,
    /// Packed expert slices already on the device. The budget is one route
    /// for every trunk layer: eight experts, three projections each.
    experts: ExpertArena,
    /// Packed expert slices kept in host RAM are the mapped file's pages
    /// (page cache), not a heap copy.
    cpu_expert_layers: usize,
    /// Paged KV VRAM budget in bytes (see [`crate::kv`]).
    kv_vram_bytes: usize,
    /// Reusable staging buffer for one layer's expert tensors during prefill.
    prefill_stage: Option<backend::Tensor<1>>,
    /// cubek attention workspace reused across prefill chunks and layers.
    attn_scratch: hoshino_kernels::attention::DecodeScratch,
}

/// First N trunk layers compute their routed experts on the host from the
/// mapped file pages; the rest stay on the device. Default 0 (all device):
/// with the 2 GiB chunked arena (86% hits) ctx128/max8 GSQ reads decode
/// N=0 202 ms/tok with GPU busy ~55-58% in the decode window, against
/// N=20 353 ms/tok with ~26-34% GPU: the earlier N=20 default was measured
/// against the 1 GiB arena where N=0 only hit 64%.
/// Total arena budget across chunks. 2 GiB hands out ~4.7k slots (~85% hits
/// on GSQ ctx128) and the chunked layout lets a 3 GiB setting work where the
/// old single-buffer arena panicked. Clamped to 4 GiB so a bad value cannot
/// exhaust VRAM; chunks stop growing at that cap instead of failing.
const MAX_ARENA_BYTES: usize = 5 << 30;

/// Per-chunk token cap for the batched prefill dense half.
const PREFILL_CHUNK: usize = 256;

impl Trunk {
    /// Load the trunk with the runtime sizing knobs from [`crate::TrunkConfig`].
    pub fn load(file: &GgufFile, cfg: &crate::TrunkConfig) -> Result<Self, String> {
        let hp = Hparams::from_gguf(file)?;
        let layers = hp.trunk_layers();
        let cpu_expert_layers = cfg.cpu_expert_layers.min(layers);
        let arena_budget_bytes = cfg.arena_bytes.min(MAX_ARENA_BYTES);
        let kv_vram_bytes = cfg.kv_vram_bytes;
        tracing::info!(
            cpu_expert_layers,
            trunk_layers = layers,
            arena_budget_bytes,
            kv_vram_bytes,
            "trunk config: expert placement, arena budget, paged KV budget"
        );

        let emb = EmbTable::open(file, &hp)?;

        let mut gdn = Vec::with_capacity(layers);
        let mut attn = Vec::with_capacity(layers);
        let mut hc_attn = Vec::with_capacity(layers);
        let mut hc_ffn = Vec::with_capacity(layers);
        let mut moe = Vec::with_capacity(layers);
        let mut banks = Vec::with_capacity(layers);
        let mut ple = Vec::with_capacity(layers);
        let mut indexer = Vec::with_capacity(layers);
        for layer in 0..layers {
            gdn.push(
                hp.recurrent[layer]
                    .then(|| GdnWeights::load(file, layer))
                    .transpose()?,
            );
            attn.push(
                (!hp.recurrent[layer])
                    .then(|| AttnWeights::load(file, layer, &hp))
                    .transpose()?,
            );
            hc_attn.push(HcMix::load_block(
                file,
                layer,
                "attn",
                hp.hc,
                hp.n_embd,
                hp.hc_low_rank,
                hp.eps,
            )?);
            hc_ffn.push(HcMix::load_block(
                file,
                layer,
                "ffn",
                hp.hc,
                hp.n_embd,
                hp.hc_low_rank,
                hp.eps,
            )?);
            moe.push(MoeWeights::load(
                file,
                layer,
                hp.n_embd,
                hp.n_ff_exp,
                hp.n_expert,
                hp.n_ff_shexp,
            )?);
            banks.push(MoeBanks::open(file, layer)?);
            ple.push(if hp.ple_layers.contains(&layer) {
                Some(Ple::load(file, layer, &hp)?)
            } else {
                None
            });
            indexer.push(if hp.compress_ratios[layer] > 0 {
                Some(IndexerWeights::load(
                    file,
                    layer,
                    &hp,
                    hp.compress_ratios[layer],
                )?)
            } else {
                None
            });
        }
        if ple.iter().all(Option::is_none) && !hp.ple_layers.is_empty() {
            return Err(format!(
                "qwen4exp PLE is listed on layers {:?}, none of which are trunk layers",
                hp.ple_layers
            ));
        }
        // Packed dense weights leave most of the 8 GB card free for expert
        // slices, so the cache holds as many routes as the budget buys. The
        // arena chunks its slots across 256 MiB buffers, so the budget is a
        // total, not one allocation.
        let slot_bytes = banks
            .iter()
            .flat_map(|b| {
                [
                    b.gate.max_slice_bytes(),
                    b.up.max_slice_bytes(),
                    b.down.max_slice_bytes(),
                ]
            })
            .max()
            .unwrap_or(4);
        let expert_slots = (arena_budget_bytes / slot_bytes.max(4)).max(1);
        let gpu_expert_bytes: usize = (cpu_expert_layers..layers)
            .map(|l| {
                banks[l].gate.max_slice_bytes()
                    + banks[l].up.max_slice_bytes()
                    + banks[l].down.max_slice_bytes()
            })
            .sum::<usize>()
            * hp.n_expert;
        let needed_slots = (layers - cpu_expert_layers) * hp.n_expert * 3;
        let static_fit = gpu_expert_bytes > 0
            && gpu_expert_bytes <= arena_budget_bytes
            && expert_slots >= needed_slots;
        let align_slots = if static_fit { hp.n_expert * 3 } else { 1 };
        let head = Head::load(file, hp.n_embd)?;
        let head_dev = head.to_device(&backend::vulkan_device())?;
        let mut experts = ExpertArena::new_aligned(
            &backend::vulkan_device(),
            slot_bytes,
            expert_slots,
            align_slots,
        );
        // Magnitude-style static placement: for the layers that stay on the
        // device, upload every routed expert slice once at load so the token
        // path never pays a per-miss upload. Only when the GPU layers' expert
        // bytes fit in the arena budget (i.e. a split with enough host layers).
        if static_fit {
            for layer in cpu_expert_layers..layers {
                for proj in 0..3usize {
                    for expert in 0..hp.n_expert {
                        match proj {
                            0 => {
                                let (g, _) = banks[layer].gate.locate(expert).unwrap();
                                let _ = cached_weight(&mut experts, layer, 0, expert, g);
                            }
                            1 => {
                                let (g, _) = banks[layer].up.locate(expert).unwrap();
                                let _ = cached_weight(&mut experts, layer, 1, expert, g);
                            }
                            _ => {
                                let (g, _) = banks[layer].down.locate(expert).unwrap();
                                let _ = cached_weight(&mut experts, layer, 2, expert, g);
                            }
                        }
                    }
                }
            }
            tracing::info!(
                gpu_expert_bytes,
                "statically uploaded all GPU-layer expert slices"
            );
        }
        Ok(Self {
            head_mix: HcMix::load_head(file, hp.hc, hp.n_embd, hp.hc_low_rank, hp.eps)?,
            head,
            head_dev,
            dense: DenseCache::new(),
            hp,
            emb,
            gdn,
            attn,
            hc_attn,
            hc_ffn,
            moe,
            banks,
            ple,
            indexer,
            experts,
            cpu_expert_layers,
            kv_vram_bytes,
            prefill_stage: None,
            attn_scratch: hoshino_kernels::attention::DecodeScratch::new(),
        })
    }

    /// The hidden width.
    pub fn n_embd(&self) -> usize {
        self.hp.n_embd
    }

    /// Trunk blocks this step runs. The MTP block is not one of them.
    pub fn n_layers(&self) -> usize {
        self.hp.trunk_layers()
    }

    /// One token's embedding, copied `hc` times into the widened residual.
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, String> {
        let row = token as usize;
        if row >= self.hp.n_vocab {
            return Err(format!(
                "token {token} is outside the vocabulary of {}",
                self.hp.n_vocab
            ));
        }
        let src = self.emb.row(row)?;
        let mut res = vec![0.0f32; self.hp.hc_width()];
        for stream in 0..self.hp.hc {
            res[stream * self.hp.n_embd..(stream + 1) * self.hp.n_embd].copy_from_slice(&src);
        }
        Ok(res)
    }

    /// The trunk forward for one token: block stack, then the output mix.
    /// Returns the mixed hidden state on the device.
    fn forward_trunk(
        &mut self,
        token: u32,
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<backend::Tensor<1>, String> {
        let device = backend::vulkan_device();
        let mut res_t = backend::upload_f32(&device, &self.embed(token)?);
        let prev = state.tokens.clone();
        for layer in 0..self.hp.trunk_layers() {
            res_t = self.block(layer, res_t, token, &prev, pos, state)?;
        }
        state.tokens.push(token);
        let (mixed, inject) = mix_tensor(&res_t, &self.head_mix, &mut self.dense)?;
        if inject.is_some() {
            return Err("the output mixer has inject rows, so it is a block mixer".into());
        }
        Ok(mixed)
    }

    /// Run one token at position `pos`, updating `state` in place, and return
    /// the logits in vocabulary order.
    #[tracing::instrument(skip_all, level = "trace", fields(pos), err)]
    pub fn step(
        &mut self,
        token: u32,
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<Vec<f32>, String> {
        let mixed = self.forward_trunk(token, pos, state)?;
        tracing::trace_span!("head").in_scope(|| {
            let mixed = backend::read_f32(&mixed, self.hp.n_embd)?;
            let logits = self.head.logits_device(&mixed, &self.head_dev)?;
            Ok(logits)
        })
    }

    /// Greedy next token with the head gather and argmax on the device: only
    /// the token id crosses back, not the vocabulary-sized logits.
    #[tracing::instrument(name = "step", skip_all, level = "trace", fields(pos), err, ret)]
    pub fn greedy_step(
        &mut self,
        token: u32,
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<u32, String> {
        let mixed = self.forward_trunk(token, pos, state)?;
        tracing::trace_span!("head").in_scope(|| self.head.greedy_device(&mixed, &self.head_dev))
    }

    /// The greedy token: the vocabulary entry with the largest logit.
    pub fn greedy(
        &mut self,
        token: u32,
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<u32, String> {
        let logits = self.step(token, pos, state)?;
        Ok(argmax(&logits) as u32)
    }

    #[tracing::instrument(skip_all, level = "trace", fields(layer, pos), err)]
    fn block(
        &mut self,
        layer: usize,
        mut res_t: backend::Tensor<1>,
        token: u32,
        prev: &[u32],
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<backend::Tensor<1>, String> {
        let device = backend::vulkan_device();
        if let Some(ple) = &self.ple[layer] {
            // The n-gram embedding gathers rows on the host, so this one layer
            // crosses back for its block and returns to the device after.
            res_t = tracing::debug_span!("ple").in_scope(|| -> Result<_, String> {
                let mut res = backend::read_f32(&res_t, self.hp.hc_width())?;
                ple.apply(&mut res, token, prev, &mut state.ple[layer])?;
                Ok(backend::upload_f32(&device, &res))
            })?;
        }
        let (attn_dst, attn_inject) = mix_tensor(&res_t, &self.hc_attn[layer], &mut self.dense)?;
        let attn_inject = attn_inject.expect("a block mixer has inject rows");
        let sub = if self.hp.recurrent[layer] {
            let w = self.gdn[layer]
                .as_ref()
                .expect("a recurrent layer has its weights");
            let st = state.gdn[layer]
                .as_mut()
                .expect("a recurrent layer has its state");
            gdn_block_tensor(&attn_dst, w, st, pos, GateAct::Sigmoid, &mut self.dense)?
        } else {
            let w = self.attn[layer]
                .as_ref()
                .expect("an attention layer has its weights");
            let keep = match &self.indexer[layer] {
                Some(ix) => Some(tracing::debug_span!("indexer").in_scope(|| {
                    ix.select_tensor(
                        &attn_dst,
                        &mut state.idx_k[layer],
                        &mut state.idx_k_dev[layer],
                        &mut state.idx_pos[layer],
                        pos,
                        &self.hp,
                        &mut self.dense,
                    )
                })?),
                None => None,
            };
            attention_tensor(
                &attn_dst,
                w,
                &mut state.kv[layer],
                &self.hp,
                pos,
                keep.as_deref(),
                &mut self.dense,
            )?
        };
        res_t = tracing::debug_span!("combine")
            .in_scope(|| combine_tensor(res_t, &sub, &attn_inject, self.hp.hc, self.hp.n_embd));

        let (ffn_dst, ffn_inject) = mix_tensor(&res_t, &self.hc_ffn[layer], &mut self.dense)?;
        let ffn_inject = ffn_inject.expect("a block mixer has inject rows");
        let n_used = self.hp.n_expert_used;
        let sub = if layer < self.cpu_expert_layers {
            // Host-resident layers compute their routed experts on the host
            // from the mapped file pages: no arena slot, no upload.
            let x = backend::read_f32(&ffn_dst, self.moe[layer].n_embd)?;
            let out = moe_ffn(&x, &self.moe[layer], &self.banks[layer], n_used)?;
            backend::upload_f32(&device, &out)
        } else {
            moe_ffn_device(
                &ffn_dst,
                &self.moe[layer],
                &self.banks[layer],
                n_used,
                layer,
                &mut self.experts,
                &mut self.dense,
            )?
        };
        let res_t = tracing::debug_span!("combine")
            .in_scope(|| combine_tensor(res_t, &sub, &ffn_inject, self.hp.hc, self.hp.n_embd));
        Ok(res_t)
    }

    /// Batched prefill for `ids[start..]`, where `start == state.tokens.len()`.
    /// Layer-major: every layer takes the whole batch before the next one, so
    /// a layer's expert tensors are staged once per prompt instead of once per
    /// 256-token chunk. Returns the mixed hidden of the last prompt token.
    #[tracing::instrument(skip_all, level = "trace", fields(tokens = ids.len()), err)]
    pub fn prefill(
        &mut self,
        ids: &[u32],
        state: &mut TrunkState,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<backend::Tensor<1>>, String> {
        let start = state.tokens.len();
        let n = ids.len().checked_sub(start).ok_or_else(|| {
            format!(
                "prefill: state has {} tokens, prompt has {}",
                state.tokens.len(),
                ids.len()
            )
        })?;
        if n == 0 {
            return Err("prefill: no prompt tokens to run".into());
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        let hp = self.hp.clone();
        let device = backend::vulkan_device();
        let ne = hp.n_embd;
        let hc = hp.hc;
        let hcw = hc * ne;
        let inv_hc = 1.0 / hc as f32;
        let layers = hp.trunk_layers();

        // Residual for the whole batch: hc copies of each token's embedding.
        let mut host = vec![0.0f32; n * hcw];
        for (i, &tok) in ids[start..].iter().enumerate() {
            if i % 256 == 0 && crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            let row = self.emb.row(tok as usize)?;
            for s in 0..hc {
                host[i * hcw + s * ne..i * hcw + (s + 1) * ne].copy_from_slice(&row);
            }
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        let mut res = backend::upload_f32(&device, &host);
        drop(host);

        // One queue means a span around a launch times only the enqueue: the
        // kernels surface wherever the queue next drains. Fencing after each
        // phase puts that phase's GPU time inside its own span.

        for layer in 0..layers {
            let _layer = tracing::trace_span!("layer").entered();
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            if self.ple[layer].is_some() {
                let _phase = tracing::trace_span!("phase_ple").entered();
                let ple = self.prefill_ple(res, ids, start, n, state, layer, cancel)?;
                crate::span_time::step_fence();
                let Some(next) = ple else { return Ok(None) };
                res = next;
            }
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            let (moe_in, inject2) = {
                let _phase = tracing::trace_span!("phase_dense").entered();
                let dense = self.prefill_dense(&res, start, n, state, layer, cancel)?;
                crate::span_time::step_fence();
                let Some(v) = dense else { return Ok(None) };
                v
            };
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            let moe_out = {
                let _phase = tracing::trace_span!("phase_moe").entered();
                let cpu_moe = std::env::var("HOSHINO_CPU_MOE_PREFILL").is_ok();
                let moe = if layer < self.cpu_expert_layers && cpu_moe {
                    moe_ffn_prefill_cpu(
                        &moe_in,
                        n,
                        &self.moe[layer],
                        &self.banks[layer],
                        hp.n_expert_used,
                        &mut self.dense,
                        cancel,
                    )
                } else if layer < self.cpu_expert_layers {
                    moe_ffn_prefill_host(
                        &moe_in,
                        n,
                        &self.moe[layer],
                        &self.banks[layer],
                        hp.n_expert_used,
                        &mut self.dense,
                        &mut self.prefill_stage,
                        cancel,
                    )
                } else {
                    moe_ffn_prefill(
                        &moe_in,
                        n,
                        &self.moe[layer],
                        &self.banks[layer],
                        hp.n_expert_used,
                        layer,
                        &self.experts,
                        &mut self.dense,
                        &mut self.prefill_stage,
                        cancel,
                    )
                };
                crate::span_time::step_fence();
                let Some(v) = moe? else { return Ok(None) };
                v
            };
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            res = {
                let _phase = tracing::trace_span!("phase_combine").entered();
                let r = combine_prefill(res, moe_out, inject2, n, hc, ne, inv_hc);
                crate::span_time::step_fence();
                r
            };
        }

        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        // Head input: the last prompt token's mixed residual.
        let last = res.clone().narrow(0, (n - 1) * hcw, hcw);
        let (mixed, _) = mix_tensor_batch(&last, &self.head_mix, &mut self.dense, 1)?;
        state.tokens = ids.to_vec();
        Ok(Some(mixed))
    }

    /// PLE pass over the whole prompt before the attn mix.
    ///
    /// The key/value projections over every prompt token run as one GPU GEMM
    /// (the per-token GEMVs are the bulk of PLE's cost); the gate, RMS, conv
    /// and residual add stay on host with the projected inputs.
    #[tracing::instrument(skip_all, level = "trace", fields(layer, tokens = n), err)]
    fn prefill_ple(
        &mut self,
        res: backend::Tensor<1>,
        ids: &[u32],
        start: usize,
        n: usize,
        state: &mut TrunkState,
        layer: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<backend::Tensor<1>>, String> {
        let ne = self.hp.n_embd;
        let hcw = self.hp.hc * ne;
        let device = backend::vulkan_device();
        let ple = self.ple[layer].as_ref().expect("PLE layer has weights");
        let mut host =
            tracing::trace_span!("ple_read").in_scope(|| backend::read_f32(&res, n * hcw))?;

        // Gather every token's PLE embedding and project key/value in one
        // batched GPU GEMM, then bring both back once.
        let (key_host, value_host) = tracing::trace_span!("ple_proj_gpu").in_scope(
            || -> Result<(Vec<f32>, Vec<f32>), String> {
                let mut embs = Vec::with_capacity(n * ne);
                for (i, &tok) in ids[start..].iter().enumerate() {
                    if crate::arch::cancel_requested(cancel) {
                        break;
                    }
                    embs.extend(ple.gather_token(tok, &ids[..start + i])?);
                }
                let emb_t = backend::upload_f32(&device, &embs);
                let key_w = self.dense.get(&device, ple.key_weight());
                let val_w = self.dense.get(&device, ple.value_weight());
                let key_t = backend::matmul_f32(
                    key_w,
                    emb_t.clone(),
                    backend::alloc_f32(&device, n * hcw),
                    hcw,
                    ne,
                    n,
                );
                let val_t = backend::matmul_f32(
                    val_w,
                    emb_t,
                    backend::alloc_f32(&device, n * ne),
                    ne,
                    ne,
                    n,
                );
                Ok((
                    backend::read_f32(&key_t, n * hcw)?,
                    backend::read_f32(&val_t, n * ne)?,
                ))
            },
        )?;

        tracing::trace_span!("ple_cpu").in_scope(|| -> Result<(), String> {
            for (i, &tok) in ids[start..].iter().enumerate() {
                let _ = tok;
                if crate::arch::cancel_requested(cancel) {
                    return Ok(());
                }
                ple.apply_proj(
                    &mut host[i * hcw..(i + 1) * hcw],
                    &key_host[i * hcw..(i + 1) * hcw],
                    &value_host[i * ne..(i + 1) * ne],
                    &mut state.ple[layer],
                )?;
            }
            Ok(())
        })?;
        if crate::arch::cancel_requested(cancel) {
            return Ok(None);
        }
        let res =
            tracing::trace_span!("ple_upload").in_scope(|| backend::upload_f32(&device, &host));
        Ok(Some(res))
    }

    /// Dense half of one layer, chunked so per-chunk activations stay bounded.
    #[tracing::instrument(skip_all, level = "trace", fields(layer, tokens = n), err)]
    fn prefill_dense(
        &mut self,
        res: &backend::Tensor<1>,
        start: usize,
        n: usize,
        state: &mut TrunkState,
        layer: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<(backend::Tensor<1>, backend::Tensor<1>)>, String> {
        let device = backend::vulkan_device();
        let ne = self.hp.n_embd;
        let hc = self.hp.hc;
        let mut moe_in = backend::alloc_f32(&device, n * ne);
        let mut inject2 = backend::alloc_f32(&device, n * hc);
        let mut off = 0usize;
        while off < n {
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
            let count = PREFILL_CHUNK.min(n - off);
            let (ffn_dst, ffn_inject) =
                self.prefill_dense_chunk(res, state, layer, start, off, count)?;
            moe_in = backend::copy_f32(ffn_dst, 0, moe_in, off * ne, count * ne);
            inject2 = backend::copy_f32(ffn_inject, 0, inject2, off * hc, count * hc);
            off += count;
            if crate::arch::cancel_requested(cancel) {
                return Ok(None);
            }
        }
        Ok(Some((moe_in, inject2)))
    }

    /// Mix -> mixer -> combine -> ffn mix for one chunk of one layer.
    #[allow(clippy::too_many_arguments)]
    #[tracing::instrument(skip_all, level = "trace", fields(layer, start, off, count), err)]
    fn prefill_dense_chunk(
        &mut self,
        res: &backend::Tensor<1>,
        state: &mut TrunkState,
        layer: usize,
        start: usize,
        off: usize,
        count: usize,
    ) -> Result<(backend::Tensor<1>, backend::Tensor<1>), String> {
        let hp = self.hp.clone();
        let hcw = hp.hc * hp.n_embd;
        let res_chunk = res.clone().narrow(0, off * hcw, count * hcw);
        let (attn_dst, attn_inject) = tracing::trace_span!("dense_mix_attn").in_scope(|| {
            let out = mix_tensor_batch(&res_chunk, &self.hc_attn[layer], &mut self.dense, count);
            crate::span_time::step_fence();
            out
        })?;
        let attn_inject = attn_inject.expect("a block mixer has inject rows");
        let sub = self.prefill_mixer(&attn_dst, state, layer, start + off, count)?;
        let _ = tracing::trace_span!("dense_combine_attn").in_scope(|| {
            let r = combine_prefill(
                res_chunk,
                sub,
                attn_inject,
                count,
                hp.hc,
                hp.n_embd,
                1.0 / hp.hc as f32,
            );
            crate::span_time::step_fence();
            r
        });
        let res_chunk = res.clone().narrow(0, off * hcw, count * hcw);
        let (ffn_dst, ffn_inject) = tracing::trace_span!("dense_mix_ffn").in_scope(|| {
            let out = mix_tensor_batch(&res_chunk, &self.hc_ffn[layer], &mut self.dense, count);
            crate::span_time::step_fence();
            out
        })?;
        let ffn_inject = ffn_inject.expect("a block mixer has inject rows");
        Ok((ffn_dst, ffn_inject))
    }

    /// One layer's mixer over a chunk: gated delta net or full attention.
    #[tracing::instrument(skip_all, level = "trace", fields(layer, pos, count), err)]
    fn prefill_mixer(
        &mut self,
        attn_dst: &backend::Tensor<1>,
        state: &mut TrunkState,
        layer: usize,
        pos: usize,
        count: usize,
    ) -> Result<backend::Tensor<1>, String> {
        let hp = self.hp.clone();
        if hp.recurrent[layer] {
            let w = self.gdn[layer]
                .as_ref()
                .expect("a recurrent layer has its weights");
            let st = state.gdn[layer]
                .as_mut()
                .expect("a recurrent layer has its state");
            gdn_prefill(
                attn_dst,
                w,
                st,
                pos,
                count,
                GateAct::Sigmoid,
                &mut self.dense,
            )
        } else {
            let w = self.attn[layer]
                .as_ref()
                .expect("an attention layer has its weights");
            if let Some(ix) = &self.indexer[layer] {
                indexer_prefill(
                    ix,
                    attn_dst,
                    &mut state.idx_k[layer],
                    &mut state.idx_k_dev[layer],
                    &mut state.idx_pos[layer],
                    pos,
                    count,
                    &hp,
                    &mut self.dense,
                )?;
            }
            attention_prefill(
                attn_dst,
                w,
                &mut state.kv[layer],
                &hp,
                pos,
                count,
                &mut self.dense,
                &mut self.attn_scratch,
            )
        }
    }

    /// Whether the batched prefill path can run a cold prompt of `tokens`:
    /// device expert banks in expert order, every indexer layer within the
    /// all-tokens-kept window, and the paged KV budget covering the prompt.
    pub fn prefill_supported(&self, tokens: usize) -> bool {
        if tokens == 0 || std::env::var("HOSHINO_NO_BATCHED_PREFILL").is_ok() {
            return false;
        }
        let hp = &self.hp;
        let cpu_layers = self.cpu_expert_layers.min(hp.trunk_layers());
        for layer in 0..hp.trunk_layers() {
            // Host-resident layers run per-token on CPU — no device slab needed.
            if layer < cpu_layers {
                continue;
            }
            if self.banks[layer].gate.whole_slab().is_none()
                || self.banks[layer].up.whole_slab().is_none()
                || self.banks[layer].down.whole_slab().is_none()
            {
                return false;
            }
            if let Some(ix) = &self.indexer[layer]
                && !ix.keeps_every_token(tokens, hp)
            {
                return false;
            }
        }
        let attn_layers = hp.recurrent.iter().filter(|r| !**r).count().max(1);
        let slots = crate::kv::slots_per_layer(self.kv_vram_bytes, attn_layers, hp.kv_rows());
        tokens <= slots * crate::kv::KV_BLOCK_TOKENS
    }

    /// Greedy next token from the last prompt token's mixed hidden.
    pub fn head_greedy(&self, mixed: &backend::Tensor<1>) -> Result<u32, String> {
        self.head.greedy_device(mixed, &self.head_dev)
    }

    /// Full logits from the last prompt token's mixed hidden (non-greedy
    /// sampling needs the vocabulary vector).
    pub fn head_logits(&self, mixed: &backend::Tensor<1>) -> Result<Vec<f32>, String> {
        let m = backend::read_f32(mixed, self.hp.n_embd)?;
        self.head.logits_device(&m, &self.head_dev)
    }
}

/// Combine a sublayer output over the widened residual, instrumented as its own stage.
#[tracing::instrument(skip_all, fields(count), level = "debug")]
fn combine_prefill(
    res: backend::Tensor<1>,
    sub: backend::Tensor<1>,
    inject: backend::Tensor<1>,
    count: usize,
    hc: usize,
    ne: usize,
    inv_hc: f32,
) -> backend::Tensor<1> {
    let out = backend::hc_combine_batch(res, sub, inject, count, hc, ne, inv_hc);
    out
}

/// Batched prefill attention: projections at chunk width, batched norm/RoPE,
/// a chunk KV store into the paged cache, cubek prefill attention over the
/// whole causal prefix and the gated output projection.
#[tracing::instrument(skip_all, level = "trace", fields(start, count), err)]
fn attention_prefill(
    x_t: &backend::Tensor<1>,
    w: &AttnWeights,
    cache: &mut KvCache,
    hp: &Hparams,
    start: usize,
    count: usize,
    dense: &mut DenseCache,
    scratch: &mut hoshino_kernels::attention::DecodeScratch,
) -> Result<backend::Tensor<1>, String> {
    let device = backend::vulkan_device();
    let ne = hp.n_embd;
    let q_rows = hp.q_rows();
    let kv_rows = hp.kv_rows();
    let q8x = crate::arch::dense::q8_activation_batch(&device, x_t, count * ne);
    let qg = dense.matmul_q(&device, &w.q_gate, x_t, Some(&q8x), 2 * q_rows, ne, count);
    let k_t = dense.matmul_q(&device, &w.k, x_t, Some(&q8x), kv_rows, ne, count);
    let v_t = dense.matmul_q(&device, &w.v, x_t, Some(&q8x), kv_rows, ne, count);
    let qn = backend::alloc_f32(&device, count * q_rows);
    let qn = backend::rms_norm_heads_batch(
        qg.clone(),
        dense.get(&device, &w.q_norm),
        qn,
        count,
        hp.n_head,
        hp.head_dim,
        2 * hp.head_dim,
        2 * q_rows,
        hp.eps,
    );
    let qn = backend::rope_tail_apply_batch(
        qn,
        hp.n_head,
        hp.head_dim,
        hp.rope_dim,
        start,
        count,
        hp.rope_base,
    );
    let kn = backend::alloc_f32(&device, count * kv_rows);
    let kn = backend::rms_norm_heads_batch(
        k_t,
        dense.get(&device, &w.k_norm),
        kn,
        count,
        hp.n_kv,
        hp.head_dim,
        hp.head_dim,
        kv_rows,
        hp.eps,
    );
    let kn = backend::rope_tail_apply_batch(
        kn,
        hp.n_kv,
        hp.head_dim,
        hp.rope_dim,
        start,
        count,
        hp.rope_base,
    );
    if cache.dev.is_none() {
        let attn_layers = hp.recurrent.iter().filter(|r| !**r).count().max(1);
        let slots = crate::kv::slots_per_layer(cache.kv_vram_bytes, attn_layers, kv_rows);
        let mut dev = crate::kv::PagedKv::new(&device, kv_rows, slots);
        if cache.tokens > 0 {
            let (k, v) = cache.flat_host();
            dev.load_flat(&k, &v)?;
        }
        cache.dev = Some(dev);
    }
    let dev = cache.dev.as_mut().expect("dev kv");
    if start + count > dev.capacity_tokens() {
        return Err(format!(
            "prefill attention needs {} KV tokens, the paged budget holds {}",
            start + count,
            dev.capacity_tokens()
        ));
    }
    dev.push_chunk(kn, v_t, start, count)?;
    let k_dev = dev.k_dev();
    let v_dev = dev.v_dev();
    cache.tokens = start + count;
    let scale = 1.0f32 / (hp.head_dim as f32).sqrt();
    let raw = backend::alloc_f32(&device, count * q_rows);
    let raw = backend::attn_cubek_prefill_cached(
        qn,
        k_dev,
        v_dev,
        raw,
        hp.n_head,
        hp.n_kv,
        hp.head_dim,
        count,
        start + count,
        scale,
        scratch,
    )?;
    let gated = backend::alloc_f32(&device, count * q_rows);
    let gated = backend::attn_gate_batch(raw, qg, gated, count, hp.n_head, hp.head_dim);
    let out = dense.matmul_q(&device, &w.out, &gated, None, ne, q_rows, count);
    Ok(out)
}

/// Batched indexer bookkeeping while every token is attended: projects the
/// chunk's raw keys and appends them to the device buffer and position list.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, level = "trace", fields(start, count), err)]
fn indexer_prefill(
    ix: &IndexerWeights,
    x_t: &backend::Tensor<1>,
    raw: &mut Vec<f32>,
    raw_dev: &mut Option<backend::Tensor<1>>,
    positions: &mut Vec<usize>,
    start: usize,
    count: usize,
    hp: &Hparams,
    dense: &mut DenseCache,
) -> Result<(), String> {
    let dim = hp.indexer_dim;
    let n_tokens = start + count;
    if !ix.keeps_every_token(n_tokens, hp) || !raw.is_empty() {
        return Err(format!(
            "batched prefill indexer requires every token kept (prompt {n_tokens} exceeds the top-k window)"
        ));
    }
    let device = backend::vulkan_device();
    let q8x = crate::arch::dense::q8_activation_batch(&device, x_t, count * hp.n_embd);
    let k_t = dense.matmul_q(&device, &ix.k, x_t, Some(&q8x), dim, hp.n_embd, count);
    let cap = (hp.indexer_top_k / ix.kpool + 1) * ix.kpool * dim;
    if n_tokens * dim > cap {
        return Err(format!(
            "batched prefill indexer buffer holds {} tokens, prompt is {n_tokens}",
            cap / dim
        ));
    }
    let buf = match raw_dev {
        Some(b) if b.dims()[0] >= cap => b.clone(),
        _ => {
            let b = backend::alloc_f32(&device, cap);
            *raw_dev = Some(b.clone());
            b
        }
    };
    let _ = backend::copy_f32(k_t, 0, buf, start * dim, count * dim);
    positions.extend(start..start + count);
    Ok(())
}

impl AttnWeights {
    fn load(file: &GgufFile, layer: usize, hp: &Hparams) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            q_gate: crate::arch::dense::load(
                file,
                &p("attn_q.weight"),
                2 * hp.q_rows(),
                hp.n_embd,
            )?,
            k: crate::arch::dense::load(file, &p("attn_k.weight"), hp.kv_rows(), hp.n_embd)?,
            v: crate::arch::dense::load(file, &p("attn_v.weight"), hp.kv_rows(), hp.n_embd)?,
            out: crate::arch::dense::load(file, &p("attn_output.weight"), hp.n_embd, hp.q_rows())?,
            q_norm: dense(file, &p("attn_q_norm.weight"), hp.head_dim, 1)?,
            k_norm: dense(file, &p("attn_k_norm.weight"), hp.head_dim, 1)?,
        })
    }
}

/// One full-attention layer: project, RMS-norm and partially rotate q and k,
/// attend over the cache, gate per head, project back.
/// One full-attention layer's lightning indexer: a few short heads whose
/// rectified dots pick which key-pools the attention may read.
struct IndexerWeights {
    /// `[heads * dim, n_embd]`.
    q: Dense,
    /// `[dim, n_embd]`. The raw key; the pool mean is what gets normalized.
    k: Dense,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// Cells in one pool. The header's compress ratio for this layer.
    kpool: usize,
}

impl IndexerWeights {
    fn load(file: &GgufFile, layer: usize, hp: &Hparams, kpool: usize) -> Result<Self, String> {
        if hp.rope_dim > hp.indexer_dim {
            return Err(format!(
                "rope.dimension_count {} does not fit the indexer key length {}",
                hp.rope_dim, hp.indexer_dim
            ));
        }
        let p = |s: &str| format!("blk.{layer}.{s}");
        let q_rows = hp.indexer_heads * hp.indexer_dim;
        Ok(Self {
            q: crate::arch::dense::load(file, &p("indexer.q_proj.weight"), q_rows, hp.n_embd)?,
            k: crate::arch::dense::load(
                file,
                &p("indexer.k_proj.weight"),
                hp.indexer_dim,
                hp.n_embd,
            )?,
            q_norm: dense(file, &p("indexer.q_norm.weight"), hp.indexer_dim, 1)?,
            k_norm: dense(file, &p("indexer.k_norm.weight"), hp.indexer_dim, 1)?,
            kpool,
        })
    }

    /// Append this token's raw key and return the cache rows attention may
    /// read. Pools are means of `kpool` consecutive raw keys, normalized and
    /// rotated at the first member's position; the incomplete tail is kept
    /// whole, and the rest is the top `top_k / kpool` pools by rectified score.
    fn select(
        &self,
        x: &[f32],
        raw: &mut Vec<f32>,
        positions: &mut Vec<usize>,
        pos: usize,
        hp: &Hparams,
    ) -> Result<Vec<usize>, String> {
        let dim = hp.indexer_dim;
        let heads = hp.indexer_heads;
        let mut q = vec![0.0f32; heads * dim];
        matvec(&self.q, x, &mut q, heads * dim, hp.n_embd);
        rms_norm_heads(&mut q, heads, dim, &self.q_norm, hp.eps);
        rope_tail(&mut q, heads, dim, hp.rope_dim, pos, hp.rope_base);

        let mut k = vec![0.0f32; dim];
        matvec(&self.k, x, &mut k, dim, hp.n_embd);
        self.score(q, &k, raw, positions, pos, hp)
    }

    /// The same selection with the query and key projections, and the query
    /// norm, on the device. The raw key is stored before it is normalized, so
    /// the pool mean, its norm and its RoPE stay here.
    /// True when the keep-set would be every cached token: at most
    /// `top_k / kpool` full pools exist, so no pool can be dropped (the
    /// incomplete tail is kept whole too).
    fn keeps_every_token(&self, n_tokens: usize, hp: &Hparams) -> bool {
        n_tokens / self.kpool <= hp.indexer_top_k / self.kpool
    }

    fn select_tensor(
        &self,
        x_t: &backend::Tensor<1>,
        raw: &mut Vec<f32>,
        raw_dev: &mut Option<backend::Tensor<1>>,
        positions: &mut Vec<usize>,
        pos: usize,
        hp: &Hparams,
        dense: &mut DenseCache,
    ) -> Result<Vec<usize>, String> {
        let dim = hp.indexer_dim;
        let heads = hp.indexer_heads;
        let device = backend::vulkan_device();
        let ys = backend::upload_f32(&device, &[0.0]);
        let k_t = f32_matvec(&device, dense, &ys, &self.k, x_t, dim, hp.n_embd);
        if self.keeps_every_token(positions.len() + 1, hp) && raw.is_empty() {
            // Every token is attended anyway: keep the raw key on the device
            // and skip the query projection, pool scoring and the readback.
            let cap = (hp.indexer_top_k / self.kpool + 1) * self.kpool * dim;
            let buf = match raw_dev {
                Some(b) if b.dims()[0] >= cap => b.clone(),
                _ => {
                    let b = backend::alloc_f32(&device, cap);
                    *raw_dev = Some(b.clone());
                    b
                }
            };
            let _ = backend::copy_f32(k_t, 0, buf, pos * dim, dim);
            positions.push(pos);
            return Ok((0..positions.len()).collect());
        }
        if let Some(buf) = raw_dev.take() {
            let n = positions.len();
            if n > 0 {
                let vals = backend::read_f32(&buf, n * dim)?;
                raw.extend_from_slice(&vals);
            }
        }
        let k = backend::read_f32(&k_t, dim)?;
        let q_t = f32_matvec(&device, dense, &ys, &self.q, x_t, heads * dim, hp.n_embd);
        let q = backend::read_f32(&q_t, heads * dim)?;
        let qn = backend::rms_norm_heads(
            backend::upload_f32(&device, &q),
            dense.get(&device, &self.q_norm),
            backend::alloc_f32(&device, heads * dim),
            heads,
            dim,
            dim,
            hp.eps,
        );
        let mut q = backend::read_f32(&qn, heads * dim)?;
        rope_tail(&mut q, heads, dim, hp.rope_dim, pos, hp.rope_base);
        self.score(q, &k, raw, positions, pos, hp)
    }

    /// Host-input wrapper around [`Self::select_tensor`].
    fn select_device(
        &self,
        x: &[f32],
        raw: &mut Vec<f32>,
        raw_dev: &mut Option<backend::Tensor<1>>,
        positions: &mut Vec<usize>,
        pos: usize,
        hp: &Hparams,
        dense: &mut DenseCache,
    ) -> Result<Vec<usize>, String> {
        let device = backend::vulkan_device();
        let x_t = backend::upload_f32(&device, x);
        self.select_tensor(&x_t, raw, raw_dev, positions, pos, hp, dense)
    }

    fn score(
        &self,
        q: Vec<f32>,
        k: &[f32],
        raw: &mut Vec<f32>,
        positions: &mut Vec<usize>,
        pos: usize,
        hp: &Hparams,
    ) -> Result<Vec<usize>, String> {
        let dim = hp.indexer_dim;
        let heads = hp.indexer_heads;
        raw.extend_from_slice(k);
        positions.push(pos);
        let n_tokens = positions.len();
        if raw.len() != n_tokens * dim {
            return Err(format!(
                "indexer cache has {} values for {n_tokens} keys of {dim}",
                raw.len()
            ));
        }

        let n_pool = n_tokens / self.kpool;
        let mut scores = Vec::with_capacity(n_pool);
        for p in 0..n_pool {
            let mut mean = vec![0.0f32; dim];
            for t in 0..self.kpool {
                let base = (p * self.kpool + t) * dim;
                for d in 0..dim {
                    mean[d] += raw[base + d];
                }
            }
            let inv = 1.0 / self.kpool as f32;
            for v in &mut mean {
                *v *= inv;
            }
            rms_norm_heads(&mut mean, 1, dim, &self.k_norm, hp.eps);
            rope_tail(
                &mut mean,
                1,
                dim,
                hp.rope_dim,
                positions[p * self.kpool],
                hp.rope_base,
            );
            scores.push(rectified_score(&q, &mean, heads, dim));
        }
        let keep = kept_cells(&scores, n_tokens, self.kpool, hp.indexer_top_k);
        if keep.is_empty() {
            return Err("the indexer kept no keys".into());
        }
        Ok(keep)
    }
}

/// Paged KV VRAM budget in bytes over all attention layers; the per-layer
/// slot pool is `slots_per_layer(budget, layers, kv_rows)`. The budget comes
/// from `TrunkConfig` (CLI `--kv-vram-bytes`).
fn attention(
    x: &[f32],
    w: &AttnWeights,
    cache: &mut KvCache,
    hp: &Hparams,
    pos: usize,
    keep: Option<&[usize]>,
) -> Result<Vec<f32>, String> {
    let q_rows = hp.q_rows();
    let mut q_gate = vec![0.0f32; 2 * q_rows];
    matvec(&w.q_gate, x, &mut q_gate, 2 * q_rows, hp.n_embd);
    let mut q = vec![0.0f32; q_rows];
    let mut gate = vec![0.0f32; q_rows];
    for h in 0..hp.n_head {
        let src = h * 2 * hp.head_dim;
        q[h * hp.head_dim..(h + 1) * hp.head_dim].copy_from_slice(&q_gate[src..src + hp.head_dim]);
        gate[h * hp.head_dim..(h + 1) * hp.head_dim]
            .copy_from_slice(&q_gate[src + hp.head_dim..src + 2 * hp.head_dim]);
    }
    let mut k = vec![0.0f32; hp.kv_rows()];
    matvec(&w.k, x, &mut k, hp.kv_rows(), hp.n_embd);
    let mut v = vec![0.0f32; hp.kv_rows()];
    matvec(&w.v, x, &mut v, hp.kv_rows(), hp.n_embd);

    rms_norm_heads(&mut q, hp.n_head, hp.head_dim, &w.q_norm, hp.eps);
    rms_norm_heads(&mut k, hp.n_kv, hp.head_dim, &w.k_norm, hp.eps);
    let ctx = cached_context(q, k, &v, &gate, cache, hp, pos, keep)?;
    let mut out = vec![0.0f32; hp.n_embd];
    matvec(&w.out, &ctx, &mut out, hp.n_embd, q_rows);
    Ok(out)
}

/// The same attention with the projections and the head norms on the device.
///
/// The device RoPE rotates the front of a head as half-split pairs. This layer
/// rotates adjacent pairs at the tail, so [`rope_tail`] stays. The score kernel
/// only has a window start, and the indexer keep-set is not a window, so the
/// masked dots stay here too.
#[tracing::instrument(skip_all, level = "trace", fields(pos), err)]
fn attention_tensor(
    x_t: &backend::Tensor<1>,
    w: &AttnWeights,
    cache: &mut KvCache,
    hp: &Hparams,
    pos: usize,
    keep: Option<&[usize]>,
    dense: &mut DenseCache,
) -> Result<backend::Tensor<1>, String> {
    let q_rows = hp.q_rows();
    let kv_rows = hp.kv_rows();
    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    let n = pos + 1;
    let full_keep = keep.is_none_or(|k| k.len() == n);
    if full_keep {
        // Device paged path (arXiv:2309.06180): KV goes into block-table
        // slots and attention reads through the block table; no host sync.
        if cache.dev.is_none() {
            let attn_layers = hp.recurrent.iter().filter(|r| !**r).count().max(1);
            let slots = crate::kv::slots_per_layer(cache.kv_vram_bytes, attn_layers, kv_rows);
            let mut dev = crate::kv::PagedKv::new(&device, kv_rows, slots);
            if cache.tokens > 0 {
                let (k, v) = cache.flat_host();
                dev.load_flat(&k, &v)?;
            }
            cache.dev = Some(dev);
        }
        let q8x = crate::arch::dense::q8_activation(&device, x_t, hp.n_embd);
        let qg = f32_matvec_q(
            &device,
            dense,
            &ys,
            &w.q_gate,
            x_t,
            Some(&q8x),
            2 * q_rows,
            hp.n_embd,
        );
        let qn = backend::rope_tail_apply(
            backend::rms_norm_heads(
                qg.clone(),
                dense.get(&device, &w.q_norm),
                backend::alloc_f32(&device, q_rows),
                hp.n_head,
                hp.head_dim,
                2 * hp.head_dim,
                hp.eps,
            ),
            hp.n_head,
            hp.head_dim,
            hp.rope_dim,
            pos,
            hp.rope_base,
        );
        let kn = backend::rope_tail_apply(
            backend::rms_norm_heads(
                f32_matvec_q(
                    &device,
                    dense,
                    &ys,
                    &w.k,
                    x_t,
                    Some(&q8x),
                    kv_rows,
                    hp.n_embd,
                ),
                dense.get(&device, &w.k_norm),
                backend::alloc_f32(&device, kv_rows),
                hp.n_kv,
                hp.head_dim,
                hp.head_dim,
                hp.eps,
            ),
            hp.n_kv,
            hp.head_dim,
            hp.rope_dim,
            pos,
            hp.rope_base,
        );
        let v_t = f32_matvec_q(
            &device,
            dense,
            &ys,
            &w.v,
            x_t,
            Some(&q8x),
            kv_rows,
            hp.n_embd,
        );
        let dev = cache.dev.as_mut().expect("dev kv");
        dev.push(kn, v_t, pos, hp.n_kv, hp.head_dim)?;
        cache.tokens = n;
        let cap = dev.capacity_tokens();
        let scale = 1.0f32 / (hp.head_dim as f32).sqrt();
        let scores = backend::attn_scores_paged(
            qn,
            dev.k_dev(),
            backend::alloc_f32(&device, hp.n_head * cap),
            dev.table_dev(),
            hp.n_head,
            hp.n_kv,
            hp.head_dim,
            n,
            cap,
            scale,
            0,
            dev.block_tokens(),
        );
        let scores = backend::attn_softmax(scores, hp.n_head, n, cap, 0);
        let raw = backend::attn_output_paged(
            scores,
            dev.v_dev(),
            backend::alloc_f32(&device, q_rows),
            dev.table_dev(),
            hp.n_head,
            hp.n_kv,
            hp.head_dim,
            n,
            cap,
            0,
            dev.block_tokens(),
        );
        let gated = backend::attn_gate(
            raw,
            qg,
            backend::alloc_f32(&device, q_rows),
            hp.n_head,
            hp.head_dim,
        );
        return Ok(f32_matvec(
            &device, dense, &ys, &w.out, &gated, hp.n_embd, q_rows,
        ));
    }
    // Partial keep-set: the host scoring path needs the host pages. If the
    // device store was active, export it once and continue on the host.
    if let Some(dev) = cache.dev.take() {
        if dev.tokens() > 0 {
            let (k, v) = dev.flatten()?;
            cache.load_flat(&k, &v);
        }
    }
    // Norm and tail-RoPE stay on the device (rope_tail_apply); the host loop
    // in cached_context only scores. q_gate is split host-side (interleaved
    // per head), then q/gate/k/v ride back in ONE packed sync instead of
    // five: packed = [q_normed_rope | gate | k_normed_rope | v].
    let q8x = crate::arch::dense::q8_activation(&device, x_t, hp.n_embd);
    let qg = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.q_gate,
        x_t,
        Some(&q8x),
        2 * q_rows,
        hp.n_embd,
    );
    let q_gate = backend::read_f32(&qg, 2 * q_rows)?;
    let (q, gate) = split_q_gate(&q_gate, hp);
    let qn = backend::rope_tail_apply(
        backend::rms_norm_heads(
            backend::upload_f32(&device, &q),
            dense.get(&device, &w.q_norm),
            backend::alloc_f32(&device, q_rows),
            hp.n_head,
            hp.head_dim,
            hp.head_dim,
            hp.eps,
        ),
        hp.n_head,
        hp.head_dim,
        hp.rope_dim,
        pos,
        hp.rope_base,
    );
    let kn = backend::rope_tail_apply(
        backend::rms_norm_heads(
            f32_matvec_q(
                &device,
                dense,
                &ys,
                &w.k,
                x_t,
                Some(&q8x),
                kv_rows,
                hp.n_embd,
            ),
            dense.get(&device, &w.k_norm),
            backend::alloc_f32(&device, kv_rows),
            hp.n_kv,
            hp.head_dim,
            hp.head_dim,
            hp.eps,
        ),
        hp.n_kv,
        hp.head_dim,
        hp.rope_dim,
        pos,
        hp.rope_base,
    );
    let v_t = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.v,
        x_t,
        Some(&q8x),
        kv_rows,
        hp.n_embd,
    );
    let gate_t = backend::upload_f32(&device, &gate);
    // One packed staging buffer, one sync: [qn | gate | kn | v].
    let packed = backend::alloc_f32(&device, q_rows + q_rows + kv_rows + kv_rows);
    let _ = backend::copy_f32(qn, 0, packed.clone(), 0, q_rows);
    let _ = backend::copy_f32(gate_t, 0, packed.clone(), q_rows, q_rows);
    let _ = backend::copy_f32(kn, 0, packed.clone(), 2 * q_rows, kv_rows);
    let _ = backend::copy_f32(v_t, 0, packed.clone(), 2 * q_rows + kv_rows, kv_rows);
    let all = backend::read_f32(&packed, 2 * q_rows + 2 * kv_rows)?;
    let q = all[..q_rows].to_vec();
    let k = all[2 * q_rows..2 * q_rows + kv_rows].to_vec();
    let v = all[2 * q_rows + kv_rows..].to_vec();
    // cached_context applies rope_tail again; pass rope_dim=0 semantics by
    // routing through the no-rope path: q/k are already rotated.
    let ctx = cached_context_norope(q, k, &v, &gate, cache, hp, pos, keep)?;
    let ctx_t = backend::upload_f32(&device, &ctx);
    Ok(f32_matvec(
        &device, dense, &ys, &w.out, &ctx_t, hp.n_embd, q_rows,
    ))
}

/// Host-input wrapper around [`attention_tensor`].
fn attention_device(
    x: &[f32],
    w: &AttnWeights,
    cache: &mut KvCache,
    hp: &Hparams,
    pos: usize,
    keep: Option<&[usize]>,
    dense: &mut DenseCache,
) -> Result<Vec<f32>, String> {
    let device = backend::vulkan_device();
    let x_t = backend::upload_f32(&device, x);
    let out = attention_tensor(&x_t, w, cache, hp, pos, keep, dense)?;
    backend::read_f32(&out, hp.n_embd)
}

fn split_q_gate(q_gate: &[f32], hp: &Hparams) -> (Vec<f32>, Vec<f32>) {
    let q_rows = hp.q_rows();
    let mut q = vec![0.0f32; q_rows];
    let mut gate = vec![0.0f32; q_rows];
    for h in 0..hp.n_head {
        let src = h * 2 * hp.head_dim;
        q[h * hp.head_dim..(h + 1) * hp.head_dim].copy_from_slice(&q_gate[src..src + hp.head_dim]);
        gate[h * hp.head_dim..(h + 1) * hp.head_dim]
            .copy_from_slice(&q_gate[src + hp.head_dim..src + 2 * hp.head_dim]);
    }
    (q, gate)
}

/// `cached_context` for q/k already rotated on the device: appends to the
/// KV cache and scores, without re-applying rope_tail.
fn cached_context_norope(
    q: Vec<f32>,
    k: Vec<f32>,
    v: &[f32],
    gate: &[f32],
    cache: &mut KvCache,
    hp: &Hparams,
    _pos: usize,
    keep: Option<&[usize]>,
) -> Result<Vec<f32>, String> {
    let q_rows = hp.q_rows();
    cache.push(&k, v);
    let tokens = cache.tokens();
    let scale = 1.0 / (hp.head_dim as f32).sqrt();
    let group = hp.n_head / hp.n_kv;
    let mut attend = vec![true; tokens];
    if let Some(keep) = keep {
        attend.fill(false);
        for &t in keep {
            if t >= tokens {
                return Err(format!("indexer kept token {t} of {tokens}"));
            }
            attend[t] = true;
        }
    }
    let mut ctx = vec![0.0f32; q_rows];
    for h in 0..hp.n_head {
        let kv = h / group;
        let mut scores = vec![0.0f32; tokens];
        for t in 0..tokens {
            if !attend[t] {
                scores[t] = f32::NEG_INFINITY;
                continue;
            }
            let mut dot = 0.0f32;
            for d in 0..hp.head_dim {
                dot += q[h * hp.head_dim + d] * cache.k_at(t, kv * hp.head_dim + d);
            }
            scores[t] = dot * scale;
        }
        softmax(&mut scores);
        for d in 0..hp.head_dim {
            let mut acc = 0.0f32;
            for t in 0..tokens {
                acc += scores[t] * cache.v_at(t, kv * hp.head_dim + d);
            }
            ctx[h * hp.head_dim + d] = acc;
        }
    }
    for i in 0..q_rows {
        ctx[i] *= sigmoid(gate[i]);
    }
    Ok(ctx)
}

/// RoPE, append the new key and value, then the masked scores and the output
/// gate. The output projection is the caller's, so the host and device paths
/// share this loop.
fn cached_context(
    mut q: Vec<f32>,
    mut k: Vec<f32>,
    v: &[f32],
    gate: &[f32],
    cache: &mut KvCache,
    hp: &Hparams,
    pos: usize,
    keep: Option<&[usize]>,
) -> Result<Vec<f32>, String> {
    let q_rows = hp.q_rows();
    // The rotated pairs sit at the tail of the head: `dimension_sections`
    // sums to `head_dim - rope_dim`, so a head is `[nope, rope)`.
    rope_tail(
        &mut q,
        hp.n_head,
        hp.head_dim,
        hp.rope_dim,
        pos,
        hp.rope_base,
    );
    rope_tail(&mut k, hp.n_kv, hp.head_dim, hp.rope_dim, pos, hp.rope_base);

    cache.push(&k, v);
    let tokens = cache.tokens();

    let scale = 1.0 / (hp.head_dim as f32).sqrt();
    let group = hp.n_head / hp.n_kv;
    // `None` is a layer with no indexer, so every cached token is visible.
    // A selection replaces the causal mask: the reference drops the kq mask
    // once the pools have been chosen.
    let mut attend = vec![true; tokens];
    if let Some(keep) = keep {
        attend.fill(false);
        for &t in keep {
            if t >= tokens {
                return Err(format!("indexer kept token {t} of {tokens}"));
            }
            attend[t] = true;
        }
    }
    let mut ctx = vec![0.0f32; q_rows];
    for h in 0..hp.n_head {
        let kv = h / group;
        let mut scores = vec![0.0f32; tokens];
        for t in 0..tokens {
            if !attend[t] {
                scores[t] = f32::NEG_INFINITY;
                continue;
            }
            let mut dot = 0.0f32;
            for d in 0..hp.head_dim {
                dot += q[h * hp.head_dim + d] * cache.k_at(t, kv * hp.head_dim + d);
            }
            scores[t] = dot * scale;
        }
        softmax(&mut scores);
        for d in 0..hp.head_dim {
            let mut acc = 0.0f32;
            for t in 0..tokens {
                acc += scores[t] * cache.v_at(t, kv * hp.head_dim + d);
            }
            ctx[h * hp.head_dim + d] = acc;
        }
    }
    for i in 0..q_rows {
        ctx[i] *= sigmoid(gate[i]);
    }
    Ok(ctx)
}

fn f32_matvec(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec(device, w, x, ys, out_dim, in_dim)
}

#[allow(clippy::too_many_arguments)]
fn f32_matvec_q(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec_q(device, w, x, q8, ys, out_dim, in_dim)
}

/// RMS-norm each head over its own `head_dim` lanes, scaled by the shared
/// `norm` gamma.
fn rms_norm_heads(x: &mut [f32], n_heads: usize, head_dim: usize, norm: &[f32], eps: f32) {
    for h in 0..n_heads {
        let base = h * head_dim;
        let mut sum = 0.0f32;
        for d in 0..head_dim {
            sum += x[base + d] * x[base + d];
        }
        let inv = 1.0 / (sum / head_dim as f32 + eps).sqrt();
        for d in 0..head_dim {
            x[base + d] *= inv * norm[d];
        }
    }
}

/// Rotate the last `rope_dim` lanes of every head, in interleaved pairs.
fn rope_tail(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    base_freq: f32,
) {
    let pairs = rope_dim / 2;
    let nope = head_dim - rope_dim;
    for h in 0..n_heads {
        for p in 0..pairs {
            let theta = pos as f32 / base_freq.powf(2.0 * p as f32 / rope_dim as f32);
            let (s, c) = theta.sin_cos();
            let i = h * head_dim + nope + 2 * p;
            let x0 = x[i];
            let x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
        }
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `sum_h relu(q_h · k) / sqrt(dim)`. The reference fills every lightning
/// indexer head-weight with that scale and sums the rectified dots.
fn rectified_score(q: &[f32], k: &[f32], n_heads: usize, dim: usize) -> f32 {
    let scale = 1.0 / (dim as f32).sqrt();
    let mut score = 0.0f32;
    for h in 0..n_heads {
        let mut dot = 0.0f32;
        for d in 0..dim {
            dot += q[h * dim + d] * k[d];
        }
        score += scale * dot.max(0.0);
    }
    score
}

/// Cache rows to attend: every cell of the highest-scoring complete pools,
/// plus the incomplete tail. `scores` has one entry per pool (`n_tokens / kpool`).
/// A tied score keeps the earlier pool.
fn kept_cells(scores: &[f32], n_tokens: usize, kpool: usize, top_k: usize) -> Vec<usize> {
    let n_pool = n_tokens / kpool;
    let n_keep = n_pool.min(top_k / kpool);
    let mut order: Vec<usize> = (0..n_pool).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut keep = Vec::with_capacity(n_keep * kpool + kpool);
    for &p in order.iter().take(n_keep) {
        keep.extend(p * kpool..(p + 1) * kpool);
    }
    keep.extend(n_pool * kpool..n_tokens);
    keep.sort_unstable();
    keep
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    hoshino_num::simd::matvec_f32(w, x, out, rows, cols);
}

fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i
}

/// Host-scheduled generation for qwen4exp. Device work is not metered, so
/// `vram_peak_mb` stays 0. A prefix hit skips the tokens already stepped.
pub struct Qwen4expArch {
    trunk: Option<Trunk>,
    prefix: Option<crate::prefix::Cache>,
    eos_id: u32,
    ctx: usize,
    /// The KV and recurrent state of the last request. A chat turn re-sends the
    /// conversation, so keeping it makes the next prompt a continuation.
    state: Option<TrunkState>,
}

impl Qwen4expArch {
    pub fn new(eos_id: u32) -> Self {
        Self {
            trunk: None,
            prefix: None,
            eos_id,
            ctx: 0,
            state: None,
        }
    }

    pub fn setup(
        &mut self,
        file: &GgufFile,
        ctx: usize,
        cfg: &crate::TrunkConfig,
    ) -> Result<(), String> {
        let trunk = Trunk::load(file, cfg)?;
        let hp = &trunk.hp;
        let arch = format!(
            "qwen4exp embd={} layers={} heads={} kv={} hd={} rope={} experts={} hc={}",
            hp.n_embd,
            hp.trunk_layers(),
            hp.n_head,
            hp.n_kv,
            hp.head_dim,
            hp.rope_dim,
            hp.n_expert,
            hp.hc
        );
        self.prefix = crate::prefix::Cache::open_f32(&file.path, file, &arch, &cfg.prefix);
        self.trunk = Some(trunk);
        self.ctx = ctx;
        Ok(())
    }
}

impl super::ModelArch for Qwen4expArch {
    fn name(&self) -> &'static str {
        "qwen4exp"
    }

    fn reset_state(&mut self) {
        self.state = None;
    }

    fn n_layers(&self) -> usize {
        self.trunk.as_ref().map(Trunk::n_layers).unwrap_or(0)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<super::GenReport, String> {
        self.generate_stream(
            prompt_ids,
            &crate::GenerateOptions::greedy(max_tokens),
            quiet,
            &mut |_| true,
        )
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<super::GenReport, String> {
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() + options.max_tokens > self.ctx {
            return Err(format!(
                "prompt {} + max_tokens {} exceeds context {}",
                prompt_ids.len(),
                options.max_tokens,
                self.ctx
            ));
        }
        if options.is_cancelled() {
            return Ok(super::GenReport::cancelled(prompt_ids.len()));
        }
        let mut state = self
            .state
            .take()
            .unwrap_or_else(|| TrunkState::new(self.trunk.as_ref().expect("arch not set up")));
        let mut sampler = crate::Sampler::new(options.sample.clone());
        let mut sampler_calls = 0u64;
        // A chat turn re-sends the conversation, so the new prompt usually
        // extends the state still in VRAM and only the new message is stepped.
        // That is cheaper than any snapshot: the prefix cache restores the last
        // 256-token grid boundary and redoes everything after it.
        let mut resume = crate::stepped::continue_len(&state.tokens, prompt_ids);
        let mut cached_tok = None;
        if resume == 0 {
            state = TrunkState::new(self.trunk.as_ref().ok_or("arch not set up")?);
            (resume, cached_tok) = take_prefix(self, &mut state, prompt_ids).unwrap_or((0, None));
        }
        let first_forced =
            crate::sample::reasoning_force(&[], options.reasoning_budget, options.think_end)
                .is_some();
        // A full hit stores the greedy argmax, not the logits. A non-greedy
        // sample cannot use that token, so it prefills cold.
        if !sampler.is_greedy()
            && !first_forced
            && resume == prompt_ids.len()
            && !prompt_ids.is_empty()
        {
            state = TrunkState::new(self.trunk.as_ref().expect("arch not set up"));
            resume = 0;
            cached_tok = None;
        }
        let cached_first = if resume == prompt_ids.len() {
            cached_tok
        } else {
            None
        };

        let prefill_start = std::time::Instant::now();
        let (lookup0, hit0) = self
            .trunk
            .as_ref()
            .map(|t| (t.experts.lookups(), t.experts.hits()))
            .unwrap_or((0, 0));
        let greedy = sampler.is_greedy();
        // Logprobs are computed from the logits, so asking for them replaces the
        // device argmax with a host read even on a greedy request.
        let want_lp = options.logprobs_top > 0;
        let mut logits = Vec::new();
        let mut greedy_next: u32 = 0;
        let prompt_len = prompt_ids.len();
        let mut prefill_cancelled = options.is_cancelled();
        let mut prefilled = resume;
        let can_batch = !prefill_cancelled
            && prompt_len > resume
            && self
                .trunk
                .as_ref()
                .is_some_and(|t| t.prefill_supported(prompt_len));
        if can_batch {
            // Distinct from the `prefill` instrument span so the two do not
            // merge into one row: this one covers the whole prompt step.
            let _ps = tracing::trace_span!("prompt", tokens = prompt_len).entered();
            let mut progress = crate::progress::Progress::prefill(quiet, prompt_len);
            let cancel = options.cancel.as_deref();
            let mixed = {
                let trunk = self.trunk.as_mut().expect("arch not set up");
                crate::arch::chunked_prefill(prompt_ids, resume, &mut progress, |upto| {
                    trunk.prefill(upto, &mut state, cancel)
                })?
            };
            progress.prefill_done(prompt_len);
            if let Some(mixed) = mixed {
                prefilled = prompt_len;
                if options.is_cancelled() {
                    prefill_cancelled = true;
                } else {
                    let boundary_tok = if greedy && !want_lp {
                        let t = self
                            .trunk
                            .as_ref()
                            .expect("arch not set up")
                            .head_greedy(&mixed)?;
                        greedy_next = t;
                        t
                    } else {
                        logits = self
                            .trunk
                            .as_ref()
                            .expect("arch not set up")
                            .head_logits(&mixed)?;
                        let t = argmax(&logits) as u32;
                        greedy_next = t;
                        t
                    };
                    if options.is_cancelled() {
                        prefill_cancelled = true;
                    } else {
                        // The prompt end is the boundary a chat turn extends.
                        store_boundary(self, &state, prompt_ids, prompt_len, boundary_tok);
                        let boundary = options.cache_boundary;
                        if boundary > 0 && boundary < prompt_len {
                            store_warm_boundary(self, &state, prompt_ids, boundary, boundary_tok);
                        }
                    }
                }
            } else {
                prefill_cancelled = true;
            }
        } else if !prefill_cancelled {
            for (pos, &token) in prompt_ids.iter().enumerate().skip(resume) {
                if options.is_cancelled() {
                    prefill_cancelled = true;
                    break;
                }
                let trunk = self.trunk.as_mut().expect("arch not set up");
                let boundary_tok = if greedy && !want_lp {
                    let t = trunk.greedy_step(token, pos, &mut state)?;
                    greedy_next = t;
                    t
                } else {
                    logits = trunk.step(token, pos, &mut state)?;
                    let t = argmax(&logits) as u32;
                    greedy_next = t;
                    t
                };
                prefilled = pos + 1;
                tracing::debug!(
                    arch = "forward",
                    phase = "prefill_progress",
                    prompt_tokens = prompt_len,
                    prefilled_tokens = prefilled,
                    prefix_cached = resume,
                    "prefill progress"
                );
                if options.is_cancelled() {
                    prefill_cancelled = true;
                    break;
                }
                if prefilled == prompt_len || crate::prefix::should_store(prefilled, prompt_len) {
                    store_boundary(self, &state, prompt_ids, prefilled, boundary_tok);
                    let boundary = options.cache_boundary;
                    if prefilled == prompt_len && boundary > 0 && boundary < prompt_len {
                        store_warm_boundary(self, &state, prompt_ids, boundary, boundary_tok);
                    }
                }
            }
        }
        // A full cache hit leaves no step to capture; re-store the end so the
        // warm entry survives more than one use.
        if !prefill_cancelled && resume == prompt_len && prompt_len > 0 {
            store_boundary(
                self,
                &state,
                prompt_ids,
                prompt_len,
                cached_first.unwrap_or(0),
            );
            let boundary = options.cache_boundary;
            if boundary > 0 && boundary < prompt_len {
                store_warm_boundary(
                    self,
                    &state,
                    prompt_ids,
                    boundary,
                    cached_first.unwrap_or(0),
                );
            }
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let computed = prefilled.saturating_sub(resume);
        let prefill_tok_s = if prefill_ms > 0.0 && computed > 0 {
            computed as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };

        let mut generated: Vec<super::Token> = Vec::with_capacity(options.max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut stop = if prefill_cancelled || options.is_cancelled() {
            super::StopReason::Cancelled
        } else {
            super::StopReason::MaxTokens
        };
        let mut decode_total_ms = 0.0f64;
        let mut steps_timed = 0usize;
        // Span scope the CLI report sums step/block/moe/head timings under.
        let _decode = tracing::trace_span!("decode").entered();
        let mut progress = crate::progress::Progress::decode(quiet, options.max_tokens);

        for step in 0..options.max_tokens {
            if stop != super::StopReason::MaxTokens {
                break;
            }
            if options.is_cancelled() {
                stop = super::StopReason::Cancelled;
                break;
            }
            let tok = if let Some(forced) = crate::sample::reasoning_force(
                &generated,
                options.reasoning_budget,
                options.think_end,
            ) {
                forced
            } else if step == 0
                && let Some(tok) = cached_first
            {
                tok
            } else if greedy {
                sampler_calls += 1;
                greedy_next
            } else {
                sampler_calls += 1;
                sampler.sample(&mut logits, &history, self.eos_id)
            };
            generated.push(super::Token::emitted(tok, &logits, options.logprobs_top));
            history.push(tok);
            progress.step(generated.len());
            if options.is_cancelled() || !on_token(tok) {
                stop = super::StopReason::Cancelled;
                break;
            }
            if tok == self.eos_id {
                stop = super::StopReason::Eos;
                break;
            }
            if generated.len() == options.max_tokens {
                break;
            }
            if options.is_cancelled() {
                stop = super::StopReason::Cancelled;
                break;
            }
            // The next token's logits. The first sample came from prefill,
            // so only these later steps are decode time.
            let t0 = std::time::Instant::now();
            if greedy && !want_lp {
                greedy_next = self.trunk.as_mut().expect("arch not set up").greedy_step(
                    tok,
                    prompt_len + step,
                    &mut state,
                )?;
            } else {
                logits = self.trunk.as_mut().expect("arch not set up").step(
                    tok,
                    prompt_len + step,
                    &mut state,
                )?;
                if greedy {
                    greedy_next = argmax(&logits) as u32;
                }
            }
            if options.is_cancelled() {
                stop = super::StopReason::Cancelled;
                break;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            decode_total_ms += ms;
            steps_timed += 1;
        }
        if stop == super::StopReason::Cancelled {
            hoshino_kernels::backend::sync();
        }
        progress.decode_done(generated.len());

        let decode_ms_per_tok = if steps_timed > 0 {
            decode_total_ms / steps_timed as f64
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms_per_tok > 0.0 {
            1000.0 / decode_ms_per_tok
        } else {
            0.0
        };
        let (expert_lookups, expert_hits) = self
            .trunk
            .as_ref()
            .map(|t| {
                (
                    t.experts.lookups().saturating_sub(lookup0),
                    t.experts.hits().saturating_sub(hit0),
                )
            })
            .unwrap_or((0, 0));

        // Hand the live state back so the next turn continues it instead of
        // rebuilding the prompt.
        self.state = Some(state);
        Ok(super::GenReport {
            tokens: generated,
            prefill_ms,
            prefill_tok_s,
            decode_ms_per_tok,
            decode_tok_s,
            counters: super::Counters {
                sampler_calls,
                expert_lookups,
                expert_hits,
                ..Default::default()
            },
            prefix_cached: resume,
            vram_peak_mb: vram_used_mb(),
            stop_reason: stop,
            ..super::GenReport::new(prompt_len)
        })
    }
}

/// Longest grid hit, written over a fresh state. A bad snapshot is dropped.
fn take_prefix(
    arch: &mut Qwen4expArch,
    state: &mut TrunkState,
    ids: &[u32],
) -> Option<(usize, Option<u32>)> {
    let found = {
        let cache = arch.prefix.as_mut()?;
        cache.longest(ids)
    };
    let (n, snap) = found?;
    let trunk = arch.trunk.as_ref()?;
    tracing::debug!(tokens = n, "prefix cache hit");
    if let Err(e) = write_prefix(state, &trunk.hp, &trunk.gdn, &snap, ids) {
        tracing::warn!(error = %e, "prefix restore failed");
        *state = TrunkState::new(trunk);
        return None;
    }
    match snap.token() {
        Ok(tok) => Some((n, Some(tok))),
        Err(e) => {
            tracing::warn!(error = %e, "prefix restore failed");
            *state = TrunkState::new(trunk);
            None
        }
    }
}

fn store_boundary(arch: &mut Qwen4expArch, state: &TrunkState, ids: &[u32], n: usize, token: u32) {
    let Some(cache) = arch.prefix.as_mut() else {
        return;
    };
    let trunk = arch.trunk.as_ref().expect("arch not set up");
    let capture = match capture_prefix(state, &trunk.gdn, &trunk.hp, n, token) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "prefix capture failed");
            return;
        }
    };
    cache.store_capture(ids, &capture);
}

/// Snapshot at an exact length. The file records which tokens it covers, so a
/// chat turn's next prompt can continue from the boundary just before the
/// template's generation marker.
fn store_warm_boundary(
    arch: &mut Qwen4expArch,
    state: &TrunkState,
    ids: &[u32],
    n: usize,
    token: u32,
) {
    if arch.prefix.is_none() || n == 0 || n > ids.len() {
        return;
    }
    let trunk = arch.trunk.as_ref().expect("arch not set up");
    let capture = match capture_prefix(state, &trunk.gdn, &trunk.hp, n, token) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "prefix capture failed");
            return;
        }
    };
    if let Some(cache) = arch.prefix.as_mut() {
        cache.store_exact(ids, &capture);
    }
}

fn capture_prefix(
    state: &TrunkState,
    gdn_w: &[Option<GdnWeights>],
    hp: &Hparams,
    n_tokens: usize,
    token: u32,
) -> Result<crate::prefix::Capture, String> {
    let mut kv_k = Vec::new();
    let mut kv_v = Vec::new();
    for (layer, kv) in state.kv.iter().enumerate() {
        if kv.is_empty() {
            continue;
        }
        let (k, v) = kv.flat();
        kv_k.push((layer, k));
        kv_v.push((layer, v));
    }
    let mut gdn = Vec::new();
    let mut conv = Vec::new();
    for (layer, st) in state.gdn.iter().enumerate() {
        if let Some(st) = st {
            let w = gdn_w
                .get(layer)
                .and_then(|w| w.as_ref())
                .ok_or_else(|| format!("recurrent layer {layer} has no weights"))?;
            let host = st.to_host(w)?;
            gdn.push((layer, host.s));
            conv.push((layer, host.ring));
        }
    }
    let mut idx_k = Vec::new();
    let mut idx_pos = Vec::new();
    for (layer, k) in state.idx_k.iter().enumerate() {
        if k.is_empty() && state.idx_pos[layer].is_empty() {
            continue;
        }
        let mut pos = Vec::with_capacity(state.idx_pos[layer].len());
        for &p in &state.idx_pos[layer] {
            pos.push(
                u32::try_from(p).map_err(|_| format!("indexer position {p} does not fit u32"))?,
            );
        }
        let keys = if k.is_empty() {
            match &state.idx_k_dev[layer] {
                Some(buf) => {
                    let n = state.idx_pos[layer].len();
                    backend::read_f32(buf, n * hp.indexer_dim)?
                }
                None => Vec::new(),
            }
        } else {
            k.clone()
        };
        idx_k.push((layer, keys));
        idx_pos.push((layer, pos));
    }
    let mut ple = Vec::new();
    for (layer, h) in state.ple.iter().enumerate() {
        if !h.is_empty() {
            ple.push((layer, h.clone()));
        }
    }
    Ok(crate::prefix::Capture {
        n_tokens,
        kv_k,
        kv_v,
        gdn,
        conv,
        idx_k,
        idx_pos,
        ple,
        token,
    })
}

fn write_prefix(
    state: &mut TrunkState,
    hp: &Hparams,
    gdn_w: &[Option<GdnWeights>],
    snap: &crate::prefix::Snapshot,
    ids: &[u32],
) -> Result<(), String> {
    let n = snap.n_tokens as usize;
    if n > ids.len() {
        return Err(format!("prefix is {n} tokens, the prompt is {}", ids.len()));
    }
    let layers = state.kv.len();
    for layer in 0..layers {
        if hp.recurrent[layer] {
            let s = snap.gdn(layer)?;
            let ring = snap.conv(layer)?;
            let st = state.gdn[layer]
                .as_mut()
                .ok_or_else(|| format!("recurrent layer {layer} has no state"))?;
            let w = gdn_w
                .get(layer)
                .and_then(|w| w.as_ref())
                .ok_or_else(|| format!("recurrent layer {layer} has no weights"))?;
            let snapshot = GdnState { ring, s };
            if st.from_host(w, &snapshot).is_err() {
                return Err(format!("gdn layer {layer} length"));
            }
        } else {
            let k = snap.kv_k(layer)?;
            let v = snap.kv_v(layer)?;
            let row = hp.kv_rows();
            if k.len() != n * row || v.len() != n * row {
                return Err(format!("kv layer {layer} length"));
            }
            state.kv[layer].load_flat(&k, &v);
        }
        if hp.compress_ratios.get(layer).copied().unwrap_or(0) > 0 {
            let k = snap.idx_k(layer)?;
            let pos = snap.idx_pos(layer)?;
            if k.len() != n * hp.indexer_dim || pos.len() != n {
                return Err(format!("indexer layer {layer} length"));
            }
            state.idx_k[layer] = k;
            state.idx_k_dev[layer] = None;
            state.idx_pos[layer] = pos.into_iter().map(|p| p as usize).collect();
        }
        if !state.ple[layer].is_empty() {
            let h = snap.ple(layer)?;
            if h.len() != state.ple[layer].len() {
                return Err(format!("ple layer {layer} length"));
            }
            state.ple[layer] = h;
        }
    }
    state.tokens = ids[..n].to_vec();
    Ok(())
}

/// Bytes of VRAM the card reports in use, in MiB. This is the whole device,
/// not this process, and it is a sample at the end of the run rather than a
/// peak taken inside a kernel.
fn vram_used_mb() -> f64 {
    let mut best = 0u64;
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return 0.0;
    };
    for ent in entries.flatten() {
        let path = ent.path().join("device/mem_info_vram_used");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(n) = text.trim().parse::<u64>() {
            best = best.max(n);
        }
    }
    best as f64 / (1024.0 * 1024.0)
}

fn dense(file: &GgufFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let mut out = dequant_row(info.kind, &bytes, out_dim * in_dim)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::Qwen4expArch;
    use crate::arch::ModelArch;

    /// A snapshot of one attention layer, plus an indexer and a PLE history,
    /// restores onto a fresh state. The grid size is not involved: this is the
    /// bytes, not the store.
    #[test]
    fn a_prefix_snapshot_restores_the_host_state() {
        let (mut hp, _, _) = attn_case();
        hp.compress_ratios = vec![2];
        hp.indexer_dim = 4;
        let mut kv = KvCache::new(4);
        kv.load_flat(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[0.1; 8]);
        let state = TrunkState {
            gdn: vec![None],
            kv: vec![kv],
            tokens: vec![9, 10],
            ple: vec![vec![0.2, 0.3]],
            idx_k: vec![vec![0.5; 8]],
            idx_k_dev: vec![None],
            idx_pos: vec![vec![0, 1]],
        };
        let cap = capture_prefix(&state, &[], &hp, 2, 11).unwrap();
        let snap = cap.snapshot(crate::prefix::KvDtype::F32, &[9, 10]).unwrap();
        let back = crate::prefix::decode(&crate::prefix::encode(&snap)).unwrap();
        let mut fresh = TrunkState {
            gdn: vec![None],
            kv: vec![KvCache::new(4)],
            tokens: Vec::new(),
            ple: vec![vec![0.0; 2]],
            idx_k: vec![Vec::new()],
            idx_k_dev: vec![None],
            idx_pos: vec![Vec::new()],
        };
        write_prefix(&mut fresh, &hp, &[], &back, &[9, 10]).unwrap();
        assert_eq!(fresh.kv[0].flat(), state.kv[0].flat());
        assert_eq!(fresh.idx_k, state.idx_k);
        assert_eq!(fresh.idx_pos, state.idx_pos);
        assert_eq!(fresh.ple, state.ple);
        assert_eq!(fresh.tokens, vec![9, 10]);
        assert_eq!(back.token().unwrap(), 11);
    }

    /// Five tokens, two per page, two hot pages. The third page spills the
    /// first, and a read of token 0 still returns what was written there.
    #[test]
    fn a_full_hot_list_spills_the_oldest_page_and_still_reads_it() {
        let mut cache = KvCache::with_budget(2, 2, 2);
        for t in 0..5 {
            let t = t as f32;
            cache.push(&[t, t + 0.5], &[10.0 + t, 0.0]);
        }
        assert_eq!(cache.spilled_pages(), 1);
        assert_eq!(cache.tokens(), 5);
        assert_eq!(cache.k_at(0, 0), 0.0);
        assert_eq!(cache.k_at(0, 1), 0.5);
        assert_eq!(cache.v_at(4, 0), 14.0);
        let (k, v) = cache.flat();
        let mut again = KvCache::with_budget(2, 2, 2);
        again.load_flat(&k, &v);
        assert_eq!(again.flat(), (k, v));
        assert_eq!(again.spilled_pages(), 1);
    }

    #[test]
    fn an_empty_prompt_is_refused() {
        let mut arch = Qwen4expArch::new(1);
        let err = arch.generate(&[], 1, true).unwrap_err();
        assert!(err.contains("empty prompt"), "{err}");
    }

    #[test]
    fn a_prompt_past_the_context_is_refused() {
        let mut arch = Qwen4expArch::new(1);
        arch.ctx = 4;
        let err = arch.generate(&[1, 2, 3], 2, true).unwrap_err();
        assert!(err.contains("exceeds context"), "{err}");
    }

    use super::*;

    const MODEL: &str = "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf";

    /// Two tokens, then a second pass that drops the first key. The device
    /// projections and norms have to match the host, including the tail RoPE.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_attention_matches_the_host() {
        let (hp, w, x) = attn_case();
        let mut dense = DenseCache::new();
        for keep in [None, Some(vec![1usize])] {
            let mut host = KvCache::new(hp.kv_rows());
            let mut dev = KvCache::new(hp.kv_rows());
            for pos in 0..2 {
                let mask = keep.as_deref().filter(|_| pos == 1);
                let h = attention(&x, &w, &mut host, &hp, pos, mask).unwrap();
                let d = attention_device(&x, &w, &mut dev, &hp, pos, mask, &mut dense).unwrap();
                for (a, b) in h.iter().zip(&d) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "keep {keep:?} pos {pos}: {h:?} vs {d:?}"
                    );
                }
            }
            let (host_k, _) = host.flat();
            let (dev_k, _) = dev.flat();
            for (a, b) in host_k.iter().zip(&dev_k) {
                assert!((a - b).abs() < 1e-4, "k cache {a} vs {b}");
            }
        }
    }

    /// Four tokens, two pools, keep one. The device projections have to pick
    /// the same pool as the host, and store the same raw key.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_indexer_matches_the_host() {
        let (mut hp, _, _) = attn_case();
        hp.indexer_heads = 2;
        hp.indexer_dim = 4;
        hp.indexer_top_k = 2;
        let dim = hp.indexer_dim;
        let heads = hp.indexer_heads;
        let n = hp.n_embd;
        let ramp = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|i| ((i % 5) as f32 - 2.0) * scale).collect()
        };
        let ix = IndexerWeights {
            q: ramp(heads * dim * n, 0.04).into(),
            k: ramp(dim * n, 0.06).into(),
            q_norm: vec![1.0; dim],
            k_norm: vec![0.8; dim],
            kpool: 2,
        };
        let x = ramp(n, 0.2);
        let mut host_raw = Vec::new();
        let mut host_pos = Vec::new();
        let mut dev_raw = Vec::new();
        let mut dev_raw_dev = None;
        let mut dev_pos = Vec::new();
        let mut dense = DenseCache::new();
        for pos in 0..4 {
            let h = ix
                .select(&x, &mut host_raw, &mut host_pos, pos, &hp)
                .unwrap();
            let d = ix
                .select_device(
                    &x,
                    &mut dev_raw,
                    &mut dev_raw_dev,
                    &mut dev_pos,
                    pos,
                    &hp,
                    &mut dense,
                )
                .unwrap();
            assert_eq!(h, d, "pos {pos}");
        }
        for (a, b) in host_raw.iter().zip(&dev_raw) {
            assert!((a - b).abs() < 1e-4, "raw key {a} vs {b}");
        }
    }

    fn attn_case() -> (Hparams, AttnWeights, Vec<f32>) {
        let hp = Hparams {
            n_layer: 1,
            n_embd: 4,
            n_head: 2,
            n_kv: 1,
            head_dim: 4,
            v_head_dim: 4,
            n_k_heads: 1,
            n_v_heads: 1,
            gdn_dim: 4,
            conv_kernel: 4,
            time_step_rank: 1,
            n_ff_exp: 4,
            n_expert: 1,
            n_expert_used: 1,
            n_ff_shexp: 4,
            hc: 1,
            hc_low_rank: 1,
            rope_dim: 2,
            rope_base: 10_000.0,
            eps: 1e-6,
            full_attention_interval: 1,
            recurrent: vec![false],
            pli_dim: 4,
            ple_layers: Vec::new(),
            indexer_heads: 0,
            indexer_dim: 4,
            indexer_top_k: 4,
            compress_ratios: vec![0],
            nextn_layers: 0,
            n_vocab: 8,
        };
        let n = hp.n_embd;
        let q_rows = hp.q_rows();
        let kv = hp.kv_rows();
        let ramp = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|i| ((i % 5) as f32 - 2.0) * scale).collect()
        };
        let w = AttnWeights {
            q_gate: ramp(2 * q_rows * n, 0.05).into(),
            k: ramp(kv * n, 0.07).into(),
            v: ramp(kv * n, 0.03).into(),
            out: ramp(n * q_rows, 0.02).into(),
            q_norm: vec![1.0; hp.head_dim],
            k_norm: vec![0.5; hp.head_dim],
        };
        (hp, w, ramp(n, 0.2))
    }

    /// The real file: one token through the whole trunk, so every piece is
    /// exercised together and the routed experts are actually read.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_runs_one_token() {
        let path = std::path::Path::new(MODEL);
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let mut trunk = Trunk::load(&file, &crate::TrunkConfig::default()).unwrap();
        let mut state = TrunkState::new(&trunk);
        let logits = trunk.step(1, 0, &mut state).unwrap();
        assert_eq!(logits.len(), trunk.hp.n_vocab);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "a logit is not finite"
        );
        assert!(logits.iter().any(|v| v.abs() > 1e-6), "every logit is zero");
    }

    #[test]
    fn the_indexer_keeps_the_top_pools_and_the_incomplete_tail() {
        // Four pools of two, budget for two pools. The lowest two drop; a
        // fifth token has no complete pool and stays.
        let scores = [0.2f32, 1.5, 0.4, 0.9];
        assert_eq!(kept_cells(&scores, 8, 2, 4), vec![2, 3, 6, 7]);
        assert_eq!(kept_cells(&scores, 9, 2, 4), vec![2, 3, 6, 7, 8]);
        // Under the budget every pool fits, so nothing is dropped.
        assert_eq!(kept_cells(&scores, 8, 2, 8), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // Equal scores keep the earlier pool.
        assert_eq!(kept_cells(&[1.0, 1.0], 4, 2, 2), vec![0, 1]);
    }

    #[test]
    fn a_negative_head_dot_does_not_score() {
        // dim 1, scale 1. Head 0 dots to 6, head 1 to -3, and only the
        // rectified 6 remains.
        assert_eq!(rectified_score(&[2.0, -1.0], &[3.0], 2, 1), 6.0);
        assert_eq!(rectified_score(&[-1.0], &[3.0], 1, 1), 0.0);
    }
}
