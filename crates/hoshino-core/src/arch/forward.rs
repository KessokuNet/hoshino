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

use crate::arch::delta::{gdn_block_device, GateAct, GdnState, GdnWeights};
use crate::arch::hc::{combine, mix_device, HcMix};
use crate::arch::head::Head;
use crate::arch::moe::{moe_ffn_device, MoeBanks, MoeWeights};
use crate::arch::ple::Ple;
use crate::arch::qwen4exp::Hparams;
use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::dequant_row;

/// The recurrent state of one sequence: one DeltaNet state per recurrent
/// layer, and the k/v cache of the full-attention layers, token-major.
pub struct TrunkState {
    gdn: Vec<Option<GdnState>>,
    /// `[tokens, n_kv * head_dim]`, one entry per trunk layer.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Tokens already stepped, oldest first. The PLE hash reads the tail.
    tokens: Vec<u32>,
    /// Conv history of each trunk layer's PLE, oldest step first. Empty where
    /// the layer has none.
    ple: Vec<Vec<f32>>,
    /// Raw indexer keys, `[tokens, indexer_dim]`, one entry per trunk layer.
    /// Pooling, the norm and RoPE happen when the pool is scored, so the
    /// stored key has none of them. Empty where the layer does not pool.
    idx_k: Vec<Vec<f32>>,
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
                .map(|w| w.as_ref().map(GdnState::new))
                .collect(),
            k: vec![Vec::new(); model.hp.trunk_layers()],
            v: vec![Vec::new(); model.hp.trunk_layers()],
            tokens: Vec::new(),
            idx_k: vec![Vec::new(); model.hp.trunk_layers()],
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
        for cache in self
            .k
            .iter_mut()
            .chain(self.v.iter_mut())
            .chain(self.idx_k.iter_mut())
        {
            cache.clear();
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
    q_gate: Vec<f32>,
    /// `[kv_rows, n_embd]` each.
    k: Vec<f32>,
    v: Vec<f32>,
    /// `[n_embd, q_rows]`.
    out: Vec<f32>,
    /// `[head_dim]` each, the RMS gamma of the query and key norm.
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// The weights one token step reads, minus the routed experts, which stay
/// mapped in [`Trunk::banks`].
pub struct Trunk {
    hp: Hparams,
    /// `[n_vocab, n_embd]`, row per token.
    emb: Vec<f32>,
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
}

impl Trunk {
    /// Load the trunk.
    pub fn load(file: &GgufFile) -> Result<Self, String> {
        let hp = Hparams::from_gguf(file)?;
        let layers = hp.trunk_layers();

        let emb_info = file
            .tensor("token_embd.weight")
            .ok_or("token_embd.weight not found")?;
        let emb_bytes = file.read_tensor_bytes_at(emb_info)?;
        let emb = dequant_row(emb_info.kind, &emb_bytes, hp.n_vocab * hp.n_embd)?;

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
        Ok(Self {
            head_mix: HcMix::load_head(file, hp.hc, hp.n_embd, hp.hc_low_rank, hp.eps)?,
            head: Head::load(file, hp.n_embd)?,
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
        let src = &self.emb[row * self.hp.n_embd..(row + 1) * self.hp.n_embd];
        let mut res = vec![0.0f32; self.hp.hc_width()];
        for stream in 0..self.hp.hc {
            res[stream * self.hp.n_embd..(stream + 1) * self.hp.n_embd].copy_from_slice(src);
        }
        Ok(res)
    }

    /// Run one token at position `pos`, updating `state` in place, and return
    /// the logits in vocabulary order.
    pub fn step(&self, token: u32, pos: usize, state: &mut TrunkState) -> Result<Vec<f32>, String> {
        let mut res = self.embed(token)?;
        let prev = state.tokens.clone();
        for layer in 0..self.hp.trunk_layers() {
            self.block(layer, &mut res, token, &prev, pos, state)?;
        }
        state.tokens.push(token);
        let mixed = mix_device(&res, &self.head_mix)?;
        if mixed.inject.is_some() {
            return Err("the output mixer has inject rows, so it is a block mixer".into());
        }
        self.head.logits_device(&mixed.dst)
    }

    /// The greedy token: the vocabulary entry with the largest logit.
    pub fn greedy(&self, token: u32, pos: usize, state: &mut TrunkState) -> Result<u32, String> {
        let logits = self.step(token, pos, state)?;
        Ok(argmax(&logits) as u32)
    }

    fn block(
        &self,
        layer: usize,
        res: &mut [f32],
        token: u32,
        prev: &[u32],
        pos: usize,
        state: &mut TrunkState,
    ) -> Result<(), String> {
        if let Some(ple) = &self.ple[layer] {
            ple.apply(res, token, prev, &mut state.ple[layer])?;
        }
        let attn = mix_device(res, &self.hc_attn[layer])?;
        let sub = if self.hp.recurrent[layer] {
            let w = self.gdn[layer]
                .as_ref()
                .expect("a recurrent layer has its weights");
            let st = state.gdn[layer]
                .as_mut()
                .expect("a recurrent layer has its state");
            gdn_block_device(&attn.dst, w, st, pos, GateAct::Sigmoid)?.y
        } else {
            let w = self.attn[layer]
                .as_ref()
                .expect("an attention layer has its weights");
            let keep = match &self.indexer[layer] {
                Some(ix) => Some(ix.select_device(
                    &attn.dst,
                    &mut state.idx_k[layer],
                    &mut state.idx_pos[layer],
                    pos,
                    &self.hp,
                )?),
                None => None,
            };
            attention_device(
                &attn.dst,
                w,
                &mut state.k[layer],
                &mut state.v[layer],
                &self.hp,
                pos,
                keep.as_deref(),
            )?
        };
        combine(
            res,
            &sub,
            attn.inject.as_ref().expect("a block mixer has inject rows"),
            self.hp.hc,
            self.hp.n_embd,
        )?;

        let ffn = mix_device(res, &self.hc_ffn[layer])?;
        let sub = moe_ffn_device(
            &ffn.dst,
            &self.moe[layer],
            &self.banks[layer],
            self.hp.n_expert_used,
        )?;
        combine(
            res,
            &sub,
            ffn.inject.as_ref().expect("a block mixer has inject rows"),
            self.hp.hc,
            self.hp.n_embd,
        )
    }
}

impl AttnWeights {
    fn load(file: &GgufFile, layer: usize, hp: &Hparams) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            q_gate: dense(file, &p("attn_q.weight"), 2 * hp.q_rows(), hp.n_embd)?,
            k: dense(file, &p("attn_k.weight"), hp.kv_rows(), hp.n_embd)?,
            v: dense(file, &p("attn_v.weight"), hp.kv_rows(), hp.n_embd)?,
            out: dense(file, &p("attn_output.weight"), hp.n_embd, hp.q_rows())?,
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
    q: Vec<f32>,
    /// `[dim, n_embd]`. The raw key; the pool mean is what gets normalized.
    k: Vec<f32>,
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
            q: dense(file, &p("indexer.q_proj.weight"), q_rows, hp.n_embd)?,
            k: dense(file, &p("indexer.k_proj.weight"), hp.indexer_dim, hp.n_embd)?,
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
    fn select_device(
        &self,
        x: &[f32],
        raw: &mut Vec<f32>,
        positions: &mut Vec<usize>,
        pos: usize,
        hp: &Hparams,
    ) -> Result<Vec<usize>, String> {
        let dim = hp.indexer_dim;
        let heads = hp.indexer_heads;
        let device = backend::vulkan_device();
        let ys = backend::upload_f32(&device, &[0.0]);
        let x_t = backend::upload_f32(&device, x);
        let q_t = f32_matvec(&device, &ys, &self.q, &x_t, heads * dim, hp.n_embd);
        let q = backend::read_f32(&q_t, heads * dim)?;
        let qn = backend::rms_norm_heads(
            backend::upload_f32(&device, &q),
            backend::upload_f32(&device, &self.q_norm),
            backend::alloc_f32(&device, heads * dim),
            heads,
            dim,
            dim,
            hp.eps,
        );
        let mut q = backend::read_f32(&qn, heads * dim)?;
        rope_tail(&mut q, heads, dim, hp.rope_dim, pos, hp.rope_base);
        let k_t = f32_matvec(&device, &ys, &self.k, &x_t, dim, hp.n_embd);
        let k = backend::read_f32(&k_t, dim)?;
        self.score(q, &k, raw, positions, pos, hp)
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

fn attention(
    x: &[f32],
    w: &AttnWeights,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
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
    let ctx = cached_context(q, k, &v, &gate, k_cache, v_cache, hp, pos, keep)?;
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
fn attention_device(
    x: &[f32],
    w: &AttnWeights,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    hp: &Hparams,
    pos: usize,
    keep: Option<&[usize]>,
) -> Result<Vec<f32>, String> {
    let q_rows = hp.q_rows();
    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    let x_t = backend::upload_f32(&device, x);
    let qg = f32_matvec(&device, &ys, &w.q_gate, &x_t, 2 * q_rows, hp.n_embd);
    let q_gate = backend::read_f32(&qg, 2 * q_rows)?;
    let (q, gate) = split_q_gate(&q_gate, hp);
    let k_t = f32_matvec(&device, &ys, &w.k, &x_t, hp.kv_rows(), hp.n_embd);
    let v_t = f32_matvec(&device, &ys, &w.v, &x_t, hp.kv_rows(), hp.n_embd);
    let k = backend::read_f32(&k_t, hp.kv_rows())?;
    let v = backend::read_f32(&v_t, hp.kv_rows())?;
    let qn = backend::rms_norm_heads(
        backend::upload_f32(&device, &q),
        backend::upload_f32(&device, &w.q_norm),
        backend::alloc_f32(&device, q_rows),
        hp.n_head,
        hp.head_dim,
        hp.head_dim,
        hp.eps,
    );
    let kn = backend::rms_norm_heads(
        backend::upload_f32(&device, &k),
        backend::upload_f32(&device, &w.k_norm),
        backend::alloc_f32(&device, hp.kv_rows()),
        hp.n_kv,
        hp.head_dim,
        hp.head_dim,
        hp.eps,
    );
    let q = backend::read_f32(&qn, q_rows)?;
    let k = backend::read_f32(&kn, hp.kv_rows())?;
    let ctx = cached_context(q, k, &v, &gate, k_cache, v_cache, hp, pos, keep)?;
    let ctx_t = backend::upload_f32(&device, &ctx);
    let out = f32_matvec(&device, &ys, &w.out, &ctx_t, hp.n_embd, q_rows);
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

/// RoPE, append the new key and value, then the masked scores and the output
/// gate. The output projection is the caller's, so the host and device paths
/// share this loop.
fn cached_context(
    mut q: Vec<f32>,
    mut k: Vec<f32>,
    v: &[f32],
    gate: &[f32],
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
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

    k_cache.extend_from_slice(&k);
    v_cache.extend_from_slice(v);
    let tokens = k_cache.len() / hp.kv_rows();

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
                dot += q[h * hp.head_dim + d] * k_cache[t * hp.kv_rows() + kv * hp.head_dim + d];
            }
            scores[t] = dot * scale;
        }
        softmax(&mut scores);
        for d in 0..hp.head_dim {
            let mut acc = 0.0f32;
            for t in 0..tokens {
                acc += scores[t] * v_cache[t * hp.kv_rows() + kv * hp.head_dim + d];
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
    ys: &backend::Tensor<1>,
    w: &[f32],
    x: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    backend::matvec(
        0,
        backend::upload_f32(device, w),
        x.clone(),
        ys.clone(),
        backend::alloc_f32(device, out_dim),
        out_dim,
        in_dim,
    )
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
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for i in 0..cols {
            acc += row[i] * x[i];
        }
        out[r] = acc;
    }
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

/// Host generation for qwen4exp.
///
/// The ternary codecs have no device matvec, so a request runs [`Trunk`]:
/// the dense weights are decoded on the CPU and the routed experts stay
/// mapped. Nothing is uploaded, so the report's `vram_peak_mb` stays 0.
pub struct Qwen4expArch {
    trunk: Option<Trunk>,
    eos_id: u32,
    ctx: usize,
}

impl Qwen4expArch {
    pub fn new(eos_id: u32) -> Self {
        Self {
            trunk: None,
            eos_id,
            ctx: 0,
        }
    }

    pub fn setup(&mut self, file: &GgufFile, ctx: usize) -> Result<(), String> {
        self.trunk = Some(Trunk::load(file)?);
        self.ctx = ctx;
        Ok(())
    }
}

impl super::ModelArch for Qwen4expArch {
    fn name(&self) -> &'static str {
        "qwen4exp"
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
        let trunk = self.trunk.as_ref().ok_or("arch not set up")?;
        let mut state = TrunkState::new(trunk);
        let mut sampler = crate::Sampler::new(options.sample.clone());
        let mut sampler_calls = 0u64;

        let prefill_start = std::time::Instant::now();
        let mut logits = Vec::new();
        for (pos, &token) in prompt_ids.iter().enumerate() {
            logits = trunk.step(token, pos, &mut state)?;
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let prompt_len = prompt_ids.len();
        let prefill_tok_s = if prefill_ms > 0.0 {
            prompt_len as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        if !quiet {
            println!("prefill tokens={prompt_len} ms={prefill_ms:.2} tok_s={prefill_tok_s:.2}");
        }

        let mut generated = Vec::with_capacity(options.max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut stop = super::StopReason::MaxTokens;
        let mut decode_total_ms = 0.0f64;
        let mut steps_timed = 0usize;

        for step in 0..options.max_tokens {
            let tok = if let Some(forced) = crate::sample::reasoning_force(
                &generated,
                options.reasoning_budget,
                options.think_end,
            ) {
                forced
            } else {
                sampler_calls += 1;
                sampler.sample(&mut logits, &history, self.eos_id)
            };
            generated.push(tok);
            history.push(tok);
            if !on_token(tok) {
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
            // The next token's logits. The first sample came from prefill,
            // so only these later steps are decode time.
            let t0 = std::time::Instant::now();
            logits = trunk.step(tok, prompt_len + step, &mut state)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            decode_total_ms += ms;
            steps_timed += 1;
            if !quiet {
                println!(
                    "step {} token={tok} decode_ms={ms:.2} tok_s={:.2}",
                    step + 1,
                    1000.0 / ms
                );
            }
        }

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
        Ok(super::GenReport {
            prompt_tokens: prompt_len,
            gen_tokens: generated.len(),
            generated,
            prefill_ms,
            prefill_tok_s,
            decode_ms_per_tok,
            decode_tok_s,
            kv_ops: 0,
            sampler_calls,
            prefix_cached: 0,
            vram_peak_mb: 0.0,
            stop_reason: stop,
        })
    }
}

fn dense(file: &GgufFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    dequant_row(info.kind, &bytes, out_dim * in_dim)
}

#[cfg(test)]
mod tests {
    use super::Qwen4expArch;
    use crate::arch::ModelArch;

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
        for keep in [None, Some(vec![1usize])] {
            let mut host_k = Vec::new();
            let mut host_v = Vec::new();
            let mut dev_k = Vec::new();
            let mut dev_v = Vec::new();
            for pos in 0..2 {
                let mask = keep.as_deref().filter(|_| pos == 1);
                let h = attention(&x, &w, &mut host_k, &mut host_v, &hp, pos, mask).unwrap();
                let d = attention_device(&x, &w, &mut dev_k, &mut dev_v, &hp, pos, mask).unwrap();
                for (a, b) in h.iter().zip(&d) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "keep {keep:?} pos {pos}: {h:?} vs {d:?}"
                    );
                }
            }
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
            q: ramp(heads * dim * n, 0.04),
            k: ramp(dim * n, 0.06),
            q_norm: vec![1.0; dim],
            k_norm: vec![0.8; dim],
            kpool: 2,
        };
        let x = ramp(n, 0.2);
        let mut host_raw = Vec::new();
        let mut host_pos = Vec::new();
        let mut dev_raw = Vec::new();
        let mut dev_pos = Vec::new();
        for pos in 0..4 {
            let h = ix
                .select(&x, &mut host_raw, &mut host_pos, pos, &hp)
                .unwrap();
            let d = ix
                .select_device(&x, &mut dev_raw, &mut dev_pos, pos, &hp)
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
            q_gate: ramp(2 * q_rows * n, 0.05),
            k: ramp(kv * n, 0.07),
            v: ramp(kv * n, 0.03),
            out: ramp(n * q_rows, 0.02),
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
        let trunk = Trunk::load(&file).unwrap();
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
