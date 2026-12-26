//! One qwen4exp token, on the host.
//!
//! A trunk block is the reference's graph, in its order: the residual is `hc`
//! copies of the hidden vector, each sublayer mixes it down to one vector,
//! runs, and scatters its output back. A recurrent layer runs the gated
//! DeltaNet; a full-attention layer runs the plain attention with its partial
//! RoPE. The routed experts stay mapped and are hinted before the step reads
//! the first of them.
//!
//! The per-layer n-gram embedding runs on the layers that carry one, before
//! that layer's mix: a hash of the token window gathers rows of
//! `per_layer_token_embd`, and the gated value plus a dilated depthwise conv
//! are added onto the residual. The lightning indexer scores a top-k of keys
//! before a full-attention layer reads them, and it has no host reference yet,
//! so a file that names one refuses to load instead of attending every key.

use crate::arch::delta::{gdn_block, GateAct, GdnState, GdnWeights};
use crate::arch::hc::{combine, mix, HcMix};
use crate::arch::head::Head;
use crate::arch::moe::{moe_ffn, MoeBanks, MoeWeights};
use crate::arch::ple::Ple;
use crate::arch::qwen4exp::Hparams;
use hoshino_gguf::loader::GgufFile;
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
        for cache in self.k.iter_mut().chain(self.v.iter_mut()) {
            cache.clear();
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
    head_mix: HcMix,
    head: Head,
}

impl Trunk {
    /// Load the trunk. Refuses a file whose header names a lightning indexer,
    /// because this step cannot score one yet and a token produced without it
    /// would not be the model's.
    pub fn load(file: &GgufFile) -> Result<Self, String> {
        let hp = Hparams::from_gguf(file)?;
        if hp.indexer_heads > 0 {
            return Err(format!(
                "qwen4exp lightning indexer has {} heads, and this step does not run it yet",
                hp.indexer_heads
            ));
        }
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
        })
    }

    /// The hidden width.
    pub fn n_embd(&self) -> usize {
        self.hp.n_embd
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
        let mixed = mix(&res, &self.head_mix)?;
        if mixed.inject.is_some() {
            return Err("the output mixer has inject rows, so it is a block mixer".into());
        }
        self.head.logits(&mixed.dst)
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
        let attn = mix(res, &self.hc_attn[layer])?;
        let sub = if self.hp.recurrent[layer] {
            let w = self.gdn[layer]
                .as_ref()
                .expect("a recurrent layer has its weights");
            let st = state.gdn[layer]
                .as_mut()
                .expect("a recurrent layer has its state");
            gdn_block(&attn.dst, w, st, pos, GateAct::Sigmoid)?.y
        } else {
            let w = self.attn[layer]
                .as_ref()
                .expect("an attention layer has its weights");
            attention(
                &attn.dst,
                w,
                &mut state.k[layer],
                &mut state.v[layer],
                &self.hp,
                pos,
            )?
        };
        combine(
            res,
            &sub,
            attn.inject.as_ref().expect("a block mixer has inject rows"),
            self.hp.hc,
            self.hp.n_embd,
        )?;

        let ffn = mix(res, &self.hc_ffn[layer])?;
        let sub = moe_ffn(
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
fn attention(
    x: &[f32],
    w: &AttnWeights,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    hp: &Hparams,
    pos: usize,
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
    v_cache.extend_from_slice(&v);
    let tokens = k_cache.len() / hp.kv_rows();

    let scale = 1.0 / (hp.head_dim as f32).sqrt();
    let group = hp.n_head / hp.n_kv;
    let mut ctx = vec![0.0f32; q_rows];
    for h in 0..hp.n_head {
        let kv = h / group;
        let mut scores = vec![0.0f32; tokens];
        for t in 0..tokens {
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
    let mut out = vec![0.0f32; hp.n_embd];
    matvec(&w.out, &ctx, &mut out, hp.n_embd, q_rows);
    Ok(out)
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

fn dense(file: &GgufFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    dequant_row(info.kind, &bytes, out_dim * in_dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf";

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
        let trunk = match Trunk::load(&file) {
            Ok(trunk) => trunk,
            Err(err) => {
                assert!(
                    err.contains("does not run it yet"),
                    "loading failed for a reason other than the missing pieces: {err}"
                );
                eprintln!("trunk step refuses this file, as it should: {err}");
                return;
            }
        };
        let mut state = TrunkState::new(&trunk);
        let logits = trunk.step(1, 0, &mut state).unwrap();
        assert_eq!(logits.len(), trunk.hp.n_vocab);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "a logit is not finite"
        );
        assert!(logits.iter().any(|v| v.abs() > 1e-6), "every logit is zero");
    }
}
