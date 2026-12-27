//! T-Qwen4's `qwen4exp` header, and the tensor every position of a forward
//! pass reads.
//!
//! Two jobs, both before any math runs: turn the `qwen4exp.*` metadata into the
//! geometry the kernels need, and name the exact tensor each position reads
//! with the shape it must have. The contract is checked against the real file
//! in `the_t_qwen4_file_matches_its_contract`: a tensor that moved or changed
//! width fails there, instead of as a quietly wrong token an hour later.

use hoshino_gguf::loader::GgufFile;
use serde_json::Value;
use std::collections::BTreeMap;

/// Hyper-connection streams (`qwen4exp.hyper_connection.count`). The residual
/// stream is `hc` copies of the hidden vector, mixed into one per sublayer.
pub const HC: usize = 4;
/// Rank of the hyper-connection mix bottleneck.
pub const HC_LOW_RANK: usize = 256;
/// Non-rotated dimensions per head (`qwen4exp.rope.dimension_sections` sums to
/// `head_dim - rope_dim`, so a head is `[nope, rope)`).
pub const ROPE_DIM: usize = 64;

/// Everything the forward pass reads out of the header, with the geometry it
/// implies already computed and cross-checked.
#[derive(Debug, Clone)]
pub struct Hparams {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    /// Attention head width (`attention.key_length`), which is twice
    /// `n_embd / n_head` in this model, so it is read rather than derived.
    pub head_dim: usize,
    /// `attention.value_length`; equal to `head_dim` here, kept separate
    /// because the kernels index k and v independently.
    pub v_head_dim: usize,
    /// DeltaNet key heads (`ssm.group_count`).
    pub n_k_heads: usize,
    /// DeltaNet value heads, `ssm.inner_size / ssm.state_size`.
    pub n_v_heads: usize,
    /// DeltaNet head width (`ssm.state_size`), also the recurrent state stride.
    pub gdn_dim: usize,
    pub conv_kernel: usize,
    /// `ssm.time_step_rank`: one decay and one beta per value head.
    pub time_step_rank: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Shared-expert FFN width, `expert_shared_feed_forward_length`.
    pub n_ff_shexp: usize,
    pub hc: usize,
    pub hc_low_rank: usize,
    /// Dimensions of each head that RoPE rotates, and the RoPE base.
    pub rope_dim: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub full_attention_interval: usize,
    /// `true` on a DeltaNet block, `false` on a full-attention one.
    pub recurrent: Vec<bool>,
    /// Per-layer embedding width (`embedding_length_per_layer_input`).
    pub pli_dim: usize,
    /// Layers that carry the per-layer embedding block.
    pub ple_layers: Vec<usize>,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    /// Cells per indexer key-pool (`attention.compress_ratios`), one entry per
    /// block. Zero on a layer that attends every key.
    pub compress_ratios: Vec<usize>,
    /// Trailing blocks that are next-token-prediction heads, not trunk layers.
    pub nextn_layers: usize,
    pub n_vocab: usize,
}

impl Hparams {
    /// Read the header from a parsed file. The vocabulary size comes from the
    /// embedding tensor, not from the tokenizer array: gguf-rs truncates long
    /// arrays, so the array length is not a reliable count.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        let n_vocab = file
            .tensor("token_embd.weight")
            .map(|t| *t.shape.last().unwrap_or(&0) as usize)
            .ok_or("qwen4exp needs token_embd.weight to size the vocabulary")?;
        Self::parse(&file.metadata, n_vocab)
    }

    pub fn parse(md: &BTreeMap<String, Value>, n_vocab: usize) -> Result<Self, String> {
        let n_layer = need_u64(md, "qwen4exp.block_count")? as usize;
        let n_embd = need_u64(md, "qwen4exp.embedding_length")? as usize;
        let n_head = need_u64(md, "qwen4exp.attention.head_count")? as usize;
        let n_kv = need_u64(md, "qwen4exp.attention.head_count_kv")? as usize;
        let head_dim = need_u64(md, "qwen4exp.attention.key_length")? as usize;
        let v_head_dim = need_u64(md, "qwen4exp.attention.value_length")? as usize;
        let n_k_heads = need_u64(md, "qwen4exp.ssm.group_count")? as usize;
        let gdn_dim = need_u64(md, "qwen4exp.ssm.state_size")? as usize;
        let inner = need_u64(md, "qwen4exp.ssm.inner_size")? as usize;
        let interval = need_u64(md, "qwen4exp.full_attention_interval")? as usize;
        let hc = opt_u64(md, "qwen4exp.hyper_connection.count").unwrap_or(HC as u64) as usize;
        let hc_low_rank = opt_u64(md, "qwen4exp.hyper_connection.low_rank")
            .unwrap_or(HC_LOW_RANK as u64) as usize;
        let rope_dim = need_u64(md, "qwen4exp.rope.dimension_count")? as usize;
        let rope_base = opt_f32(md, "qwen4exp.rope.freq_base").unwrap_or(10_000_000.0);
        let eps = opt_f32(md, "qwen4exp.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_ff_exp = need_u64(md, "qwen4exp.expert_feed_forward_length")? as usize;
        let n_expert = need_u64(md, "qwen4exp.expert_count")? as usize;
        let n_expert_used = need_u64(md, "qwen4exp.expert_used_count")? as usize;
        let n_ff_shexp = need_u64(md, "qwen4exp.expert_shared_feed_forward_length")? as usize;
        let time_step_rank = need_u64(md, "qwen4exp.ssm.time_step_rank")? as usize;
        let conv_kernel = need_u64(md, "qwen4exp.ssm.conv_kernel")? as usize;
        let pli_dim =
            opt_u64(md, "qwen4exp.embedding_length_per_layer_input").unwrap_or(0) as usize;
        let nextn_layers = opt_u64(md, "qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let indexer_heads =
            opt_u64(md, "qwen4exp.attention.indexer.head_count").unwrap_or(0) as usize;
        let indexer_dim =
            opt_u64(md, "qwen4exp.attention.indexer.key_length").unwrap_or(0) as usize;
        let indexer_top_k = opt_u64(md, "qwen4exp.attention.indexer.top_k").unwrap_or(0) as usize;

        let recurrent = bool_array(md, "qwen4exp.attention.recurrent_layers")?;
        if recurrent.len() != n_layer {
            return Err(format!(
                "qwen4exp.attention.recurrent_layers has {} entries for {n_layer} blocks",
                recurrent.len()
            ));
        }
        // The mask and the interval are two statements of the same schedule;
        // a file that disagrees with itself would lay out the wrong mixer. The
        // trailing MTP head is exempt: it repeats the last trunk block's shape
        // without belonging to the interval.
        let trunk = n_layer.saturating_sub(nextn_layers);
        for (i, &is_recurrent) in recurrent.iter().take(trunk).enumerate() {
            let want = (i + 1) % interval != 0;
            if is_recurrent != want {
                return Err(format!(
                    "block {i} is {is_recurrent} in recurrent_layers but \
                     full_attention_interval {interval} makes it {want}"
                ));
            }
        }
        if interval == 0 || !inner.is_multiple_of(gdn_dim) {
            return Err(format!(
                "ssm.inner_size {inner} does not divide into state_size {gdn_dim} heads"
            ));
        }
        if head_dim == 0 || n_head == 0 || n_expert == 0 || n_expert_used > n_expert {
            return Err(format!(
                "header geometry is empty or inconsistent: head_dim {head_dim}, \
                 heads {n_head}, experts {n_expert} with {n_expert_used} used"
            ));
        }
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
            return Err(format!(
                "rope.dimension_count {rope_dim} is not an even split of head_dim {head_dim}"
            ));
        }
        let n_v_heads = inner / gdn_dim;
        if time_step_rank < n_v_heads {
            return Err(format!(
                "ssm.time_step_rank {time_step_rank} cannot carry {n_v_heads} value heads"
            ));
        }

        let ple_layers = int_array(md, "qwen4exp.ple.layers")
            .unwrap_or_default()
            .into_iter()
            .map(|v| v as usize)
            .collect();

        // QSA only exists where the indexer pools keys. A ratio on a recurrent
        // layer would select cells the DeltaNet does not have, and a top-k
        // that is not a whole number of pools cannot be applied.
        let compress_ratios = if indexer_heads == 0 {
            vec![0; n_layer]
        } else {
            if indexer_dim == 0 || indexer_top_k == 0 {
                return Err("the indexer names heads but not a key length and a top-k".into());
            }
            let ratios = int_array(md, "qwen4exp.attention.compress_ratios")?;
            if ratios.len() != n_layer {
                return Err(format!(
                    "qwen4exp.attention.compress_ratios has {} entries for {n_layer} blocks",
                    ratios.len()
                ));
            }
            let mut out = Vec::with_capacity(n_layer);
            for (i, r) in ratios.into_iter().enumerate() {
                if r < 0 {
                    return Err(format!("block {i} compress ratio {r} is negative"));
                }
                let r = r as usize;
                if r > 0 {
                    if recurrent[i] {
                        return Err(format!(
                            "block {i} is recurrent and also pools indexer keys"
                        ));
                    }
                    if !indexer_top_k.is_multiple_of(r) {
                        return Err(format!(
                            "indexer top-k {indexer_top_k} is not a multiple of \
                             block {i}'s compress ratio {r}"
                        ));
                    }
                }
                out.push(r);
            }
            out
        };

        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_kv,
            head_dim,
            v_head_dim,
            n_k_heads,
            n_v_heads,
            gdn_dim,
            conv_kernel,
            time_step_rank,
            n_ff_exp,
            n_expert,
            n_expert_used,
            n_ff_shexp,
            hc,
            hc_low_rank,
            rope_dim,
            rope_base,
            eps,
            full_attention_interval: interval,
            recurrent,
            pli_dim,
            ple_layers,
            indexer_heads,
            indexer_dim,
            indexer_top_k,
            compress_ratios,
            nextn_layers,
            n_vocab,
        })
    }

    /// Trunk blocks, i.e. every block except the trailing MTP head.
    pub fn trunk_layers(&self) -> usize {
        self.n_layer.saturating_sub(self.nextn_layers)
    }

    /// Width of the query and gate rows of an attention block, packed
    /// interleaved per head as `[h0 q | h0 gate | h1 q | h1 gate ...]`.
    pub fn q_rows(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the k (and v) rows of an attention block.
    pub fn kv_rows(&self) -> usize {
        self.n_kv * self.head_dim
    }

    /// DeltaNet key width, one head of `gdn_dim` per key head.
    pub fn gdn_key_dim(&self) -> usize {
        self.n_k_heads * self.gdn_dim
    }

    /// DeltaNet value width: one head of `gdn_dim` per value head, which is
    /// also the `ssm_out` input width.
    pub fn gdn_value_dim(&self) -> usize {
        self.n_v_heads * self.gdn_dim
    }

    /// Short-convolution channels: q, k and v runs laid end to end.
    pub fn gdn_conv_channels(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    /// The wide residual the hyper-connection mix reads and writes.
    pub fn hc_width(&self) -> usize {
        self.hc * self.n_embd
    }

    /// The contract every tensor of a forward pass has to satisfy.
    pub fn contract(&self) -> Contract {
        let mut entries = Vec::new();
        let mut splits = Vec::new();
        let mut e = |name: String, dims: Vec<u64>| entries.push(Entry { name, dims });

        e("token_embd.weight".into(), vec![self.n_embd as u64, 0]);
        // The per-layer embedding table: `[pli_dim, merged heads]`, one column
        // per hash slot, so only its first dimension is a fixed width.
        e(
            "per_layer_token_embd.weight".into(),
            vec![self.pli_dim as u64, 0],
        );
        // The output head is stored as two codecs gathered by a permutation,
        // so only the row width is fixed and the halves must sum to the vocab.
        e("output_lo.weight".into(), vec![self.n_embd as u64, 0]);
        e("output_hi.weight".into(), vec![self.n_embd as u64, 0]);
        e("output_inv_perm".into(), vec![self.n_vocab as u64]);
        // The head mixer has no inject rows, unlike every block mixer.
        e("output_hc_norm.weight".into(), vec![self.hc_width() as u64]);
        e(
            "output_hc_up.weight".into(),
            vec![self.hc_low_rank as u64, self.hc_width() as u64],
        );
        e(
            "output_hc_down.weight".into(),
            vec![self.hc_width() as u64, self.hc_low_rank as u64],
        );

        for il in 0..self.trunk_layers() {
            let p = |s: &str| format!("blk.{il}.{s}");
            let hcw = self.hc_width() as u64;
            let lr = self.hc_low_rank as u64;
            for sub in ["attn", "ffn"] {
                e(p(&format!("hc_{sub}_norm.weight")), vec![hcw]);
                e(p(&format!("hc_{sub}_up.weight")), vec![lr, hcw]);
                // Down rows and one inject row per stream share one tensor.
                e(
                    p(&format!("hc_{sub}_down_inject.weight")),
                    vec![hcw, lr + self.hc as u64],
                );
            }
            e(
                p("ffn_gate_inp.weight"),
                vec![self.n_embd as u64, self.n_expert as u64],
            );
            e(p("ffn_gate_inp_shexp.weight"), vec![self.n_embd as u64]);
            for proj in ["gate", "up"] {
                e(
                    p(&format!("ffn_{proj}_shexp.weight")),
                    vec![self.n_embd as u64, self.n_ff_shexp as u64],
                );
                // Routed experts live in two codecs. Which half a block keeps,
                // and whether it has one at all, is checked by the split below
                // and by `ExpertBank::open`, not by a fixed shape here.
                e(
                    p(&format!("ffn_{proj}_exps.weight")),
                    vec![self.n_embd as u64, self.n_ff_exp as u64, 0],
                );
            }
            e(
                p("ffn_down_shexp.weight"),
                vec![self.n_ff_shexp as u64, self.n_embd as u64],
            );
            e(
                p("ffn_down_exps.weight"),
                vec![self.n_ff_exp as u64, self.n_embd as u64, 0],
            );
            splits.push(Split {
                lo: p("ffn_gate_exps.weight"),
                hi: p("ffn_gate_exps_hi.weight"),
                total: self.n_expert,
            });
            splits.push(Split {
                lo: p("ffn_down_exps.weight"),
                hi: p("ffn_down_exps_hi.weight"),
                total: self.n_expert,
            });

            if self.recurrent[il] {
                e(
                    p("attn_qkv_gate.weight"),
                    vec![
                        self.n_embd as u64,
                        (self.gdn_conv_channels() + self.gdn_value_dim()) as u64,
                    ],
                );
                e(
                    p("ssm_conv1d.weight"),
                    vec![self.conv_kernel as u64, self.gdn_conv_channels() as u64],
                );
                e(
                    p("ssm_beta_alpha.weight"),
                    vec![self.n_embd as u64, 2 * self.time_step_rank as u64],
                );
                e(p("ssm_a"), vec![self.time_step_rank as u64]);
                e(p("ssm_dt.bias"), vec![self.time_step_rank as u64]);
                e(p("ssm_norm.weight"), vec![self.gdn_dim as u64]);
                e(
                    p("ssm_out.weight"),
                    vec![self.gdn_value_dim() as u64, self.n_embd as u64],
                );
            } else {
                e(
                    p("attn_q.weight"),
                    vec![self.n_embd as u64, 2 * self.q_rows() as u64],
                );
                e(
                    p("attn_k.weight"),
                    vec![self.n_embd as u64, self.kv_rows() as u64],
                );
                e(
                    p("attn_v.weight"),
                    vec![self.n_embd as u64, self.kv_rows() as u64],
                );
                e(
                    p("attn_output.weight"),
                    vec![self.q_rows() as u64, self.n_embd as u64],
                );
                e(p("attn_q_norm.weight"), vec![self.head_dim as u64]);
                e(p("attn_k_norm.weight"), vec![self.head_dim as u64]);
                if self.indexer_heads > 0 {
                    e(
                        p("indexer.q_proj.weight"),
                        vec![
                            self.n_embd as u64,
                            (self.indexer_heads * self.indexer_dim) as u64,
                        ],
                    );
                    e(
                        p("indexer.k_proj.weight"),
                        vec![self.n_embd as u64, self.indexer_dim as u64],
                    );
                    e(p("indexer.q_norm.weight"), vec![self.indexer_dim as u64]);
                    e(p("indexer.k_norm.weight"), vec![self.indexer_dim as u64]);
                }
            }

            if self.ple_layers.contains(&il) {
                // The per-layer embedding block is unique to the layers that
                // carry it and its widths are its own; only its presence is
                // contractual here.
                for t in [
                    "ple_conv1d.weight",
                    "ple_key.weight",
                    "ple_value.weight",
                    "ple_norm_conv.weight",
                    "ple_norm_key.weight",
                    "ple_norm_query.weight",
                ] {
                    e(p(t), vec![]);
                }
            }
        }
        Contract { entries, splits }
    }
}

/// One tensor a forward pass reads, with its width fixed and its height free
/// where the file legitimately varies (expert splits, the gathered head).
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    /// Expected shape; `0` in a slot means "any width there". Empty means the
    /// tensor only has to exist.
    pub dims: Vec<u64>,
}

/// Two codecs that between them store every expert exactly once. The
/// frequent-expert half is optional: T-Qwen4's file carries it on 29 of the 40
/// trunk blocks and keeps all 256 experts in the bulk tensor on the rest, so a
/// block without it is ordinary, not broken.
#[derive(Debug, Clone)]
pub struct Split {
    pub lo: String,
    pub hi: String,
    pub total: usize,
}

/// The set of tensors a `qwen4exp` forward pass reads.
#[derive(Debug)]
pub struct Contract {
    pub entries: Vec<Entry>,
    pub splits: Vec<Split>,
}

impl Contract {
    /// Check the contract against `lookup`, which returns a tensor's shape by
    /// name. Pure so a test can drive it with a table of its own.
    pub fn check(&self, lookup: impl Fn(&str) -> Option<Vec<u64>>) -> Result<(), String> {
        let mut widths = BTreeMap::new();
        for entry in &self.entries {
            let shape = lookup(&entry.name).ok_or_else(|| format!("{} is missing", entry.name))?;
            if entry.dims.is_empty() {
                continue;
            }
            if shape.len() != entry.dims.len() {
                return Err(format!(
                    "{} has shape {shape:?}, expected {} dimensions",
                    entry.name,
                    entry.dims.len()
                ));
            }
            for (i, (&want, &got)) in entry.dims.iter().zip(shape.iter()).enumerate() {
                if want != 0 && want != got {
                    return Err(format!(
                        "{} is {shape:?}, but dimension {i} must be {want}",
                        entry.name
                    ));
                }
            }
            widths.insert(entry.name.as_str(), shape);
        }
        for split in &self.splits {
            let lo = lookup(&split.lo).ok_or_else(|| format!("{} is missing", split.lo))?;
            let Some(lo_n) = lo.last() else {
                return Err(format!("{} carries no expert axis", split.lo));
            };
            // A block that keeps every expert in the bulk tensor simply has no
            // frequent-expert half; the sum below still catches a truncated one.
            let hi_n = match lookup(&split.hi) {
                None => 0,
                Some(hi) => {
                    let Some(n) = hi.last() else {
                        return Err(format!("{} carries no expert axis", split.hi));
                    };
                    *n
                }
            };
            if (lo_n + hi_n) as usize != split.total {
                return Err(format!(
                    "{} holds {lo_n} experts and {} holds {hi_n}, but the router has {}",
                    split.lo, split.hi, split.total
                ));
            }
        }
        Ok(())
    }

    /// Check the contract against a parsed GGUF.
    pub fn validate(&self, file: &GgufFile) -> Result<(), String> {
        self.check(|name| file.tensor(name).map(|t| t.shape.clone()))
    }
}

fn need_u64(md: &BTreeMap<String, Value>, key: &str) -> Result<u64, String> {
    opt_u64(md, key).ok_or_else(|| format!("{key} is missing or not an integer"))
}

fn opt_u64(md: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    md.get(key).and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
    })
}

fn opt_f32(md: &BTreeMap<String, Value>, key: &str) -> Option<f32> {
    md.get(key).and_then(|v| {
        v.as_f64()
            .map(|f| f as f32)
            .or_else(|| v.as_u64().map(|u| u as f32))
    })
}

fn bool_array(md: &BTreeMap<String, Value>, key: &str) -> Result<Vec<bool>, String> {
    md.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is missing or not an array"))?
        .iter()
        .map(|v| {
            v.as_bool()
                .ok_or_else(|| format!("{key} holds a non-boolean"))
        })
        .collect()
}

fn int_array(md: &BTreeMap<String, Value>, key: &str) -> Result<Vec<i64>, String> {
    md.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is missing or not an array"))?
        .iter()
        .map(|v| {
            v.as_i64()
                .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
                .ok_or_else(|| format!("{key} holds a non-integer"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The header of T-Qwen4-35B-A3B-8.9GB, transcribed from the file.
    fn t_qwen4() -> BTreeMap<String, Value> {
        let mut recurrent = Vec::new();
        for i in 0..41 {
            recurrent.push(json!((i + 1) % 4 != 0));
        }
        // The file marks the next-token-prediction head as not recurrent.
        recurrent[40] = json!(false);
        let md = json!({
            "qwen4exp.block_count": 41,
            "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.attention.value_length": 256,
            "qwen4exp.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen4exp.attention.recurrent_layers": recurrent,
            "qwen4exp.full_attention_interval": 4,
            "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
            "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.hyper_connection.low_rank": 256,
            "qwen4exp.ssm.conv_kernel": 4,
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.inner_size": 4096,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.rope.dimension_count": 64,
            "qwen4exp.rope.freq_base": 10000000.0,
            "qwen4exp.embedding_length_per_layer_input": 128,
            "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.attention.indexer.head_count": 4,
            "qwen4exp.attention.indexer.key_length": 128,
            "qwen4exp.attention.indexer.top_k": 2048,
            "qwen4exp.attention.compress_ratios": (0..41)
                .map(|i| if (i + 1) % 4 == 0 || i == 40 { 4 } else { 0 })
                .collect::<Vec<_>>(),
        });
        md.as_object().unwrap().clone().into_iter().collect()
    }

    fn hp() -> Hparams {
        Hparams::parse(&t_qwen4(), 248_320).expect("the T-Qwen4 header parses")
    }

    #[test]
    fn the_header_gives_the_t_qwen4_geometry() {
        let h = hp();
        assert_eq!(h.trunk_layers(), 40);
        assert_eq!(h.q_rows(), 4096);
        assert_eq!(h.kv_rows(), 512);
        assert_eq!(h.gdn_key_dim(), 2048);
        assert_eq!(h.gdn_value_dim(), 4096);
        assert_eq!(h.gdn_conv_channels(), 8192);
        assert_eq!(h.hc_width(), 8192);
        assert_eq!(h.recurrent.len(), 41);
        // Full attention on every fourth trunk block, counted from one; the
        // trailing MTP head repeats block 39's shape outside the interval.
        let attention = h.recurrent[..h.trunk_layers()]
            .iter()
            .filter(|r| !**r)
            .count();
        assert_eq!(attention, 10);
        assert!(!h.recurrent[3] && h.recurrent[0] && h.recurrent[2]);
        assert!(!h.recurrent[40], "the MTP head attends");
        assert_eq!(h.ple_layers, vec![1]);
        assert_eq!(h.compress_ratios[0], 0);
        assert_eq!(h.compress_ratios[3], 4);
        assert_eq!(h.compress_ratios[40], 4);
    }

    #[test]
    fn a_compress_ratio_on_a_recurrent_block_is_refused() {
        let mut md = t_qwen4();
        let mut ratios: Vec<Value> = (0..41)
            .map(|i| json!(if (i + 1) % 4 == 0 || i == 40 { 4 } else { 0 }))
            .collect();
        ratios[0] = json!(4);
        md.insert(
            "qwen4exp.attention.compress_ratios".into(),
            Value::Array(ratios),
        );
        let err = Hparams::parse(&md, 248_320).unwrap_err();
        assert!(err.contains("block 0"), "{err}");
    }

    #[test]
    fn a_recurrent_mask_that_disagrees_with_the_interval_is_refused() {
        let mut md = t_qwen4();
        let mut mask: Vec<Value> = (0..41).map(|i| json!((i + 1) % 4 != 0)).collect();
        mask[7] = json!(true);
        md.insert(
            "qwen4exp.attention.recurrent_layers".into(),
            Value::Array(mask),
        );
        let err = Hparams::parse(&md, 248_320).unwrap_err();
        assert!(err.contains("block 7"), "{err}");
    }

    #[test]
    fn a_short_recurrent_mask_is_refused() {
        let mut md = t_qwen4();
        md.insert(
            "qwen4exp.attention.recurrent_layers".into(),
            json!([true, true, true]),
        );
        let err = Hparams::parse(&md, 248_320).unwrap_err();
        assert!(err.contains("3 entries for 41 blocks"), "{err}");
    }

    #[test]
    fn the_contract_names_both_mixers_of_every_trunk_block() {
        let h = hp();
        let c = h.contract();
        let has = |name: &str| c.entries.iter().any(|e| e.name == name);
        assert!(has("blk.0.attn_qkv_gate.weight"));
        assert!(!has("blk.0.attn_q.weight"), "block 0 is recurrent");
        assert!(has("blk.3.attn_q.weight"));
        assert!(!has("blk.3.attn_qkv_gate.weight"), "block 3 attends");
        assert!(has("blk.3.indexer.q_proj.weight"));
        assert!(has("blk.1.ple_key.weight"));
        assert!(!has("blk.0.ple_key.weight"), "only block 1 carries the PLE");
        assert!(
            !has("blk.40.ffn_gate_inp.weight"),
            "block 40 is the MTP head"
        );
        assert!(has("output_hc_up.weight"));
        let gate = c
            .entries
            .iter()
            .find(|e| e.name == "blk.0.attn_qkv_gate.weight")
            .unwrap();
        assert_eq!(gate.dims, vec![2048, 12288]);
        let down = c
            .entries
            .iter()
            .find(|e| e.name == "blk.0.hc_attn_down_inject.weight")
            .unwrap();
        assert_eq!(down.dims, vec![8192, 260]);
    }

    #[test]
    fn a_missing_tensor_names_itself() {
        let h = hp();
        let c = h.contract();
        // A table that answers every name with its contractual shape except
        // the one the test drops.
        let table: BTreeMap<String, Vec<u64>> = c
            .entries
            .iter()
            .filter(|e| e.name != "blk.5.ssm_norm.weight")
            .map(|e| (e.name.clone(), e.dims.clone()))
            .collect();
        let err = c
            .check(|n| table.get(n).cloned())
            .expect_err("the dropped tensor is reported");
        assert!(err.contains("blk.5.ssm_norm.weight is missing"), "{err}");
    }

    #[test]
    fn a_wrong_width_names_the_dimension() {
        let h = hp();
        let c = h.contract();
        let mut table: BTreeMap<String, Vec<u64>> = c
            .entries
            .iter()
            .map(|e| (e.name.clone(), e.dims.clone()))
            .collect();
        table.insert("blk.0.hc_attn_norm.weight".into(), vec![2048]);
        let err = c.check(|n| table.get(n).cloned()).unwrap_err();
        assert!(
            err.contains("blk.0.hc_attn_norm.weight") && err.contains("must be 8192"),
            "{err}"
        );
    }

    #[test]
    fn expert_halves_have_to_add_up_to_the_router() {
        let h = hp();
        let c = h.contract();
        let mut table: BTreeMap<String, Vec<u64>> = c
            .entries
            .iter()
            .map(|e| (e.name.clone(), e.dims.clone()))
            .collect();
        // Fill the free expert axes so the total is what the test controls.
        table.insert("blk.0.ffn_gate_exps.weight".into(), vec![2048, 512, 224]);
        table.insert("blk.0.ffn_gate_exps_hi.weight".into(), vec![2048, 512, 31]);
        let err = c.check(|n| table.get(n).cloned()).unwrap_err();
        assert!(err.contains("holds 31"), "{err}");
    }

    #[test]
    fn the_real_file_matches_its_contract() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            return;
        }
        let file = hoshino_gguf::open_gguf(path).expect("the T-Qwen4 file parses");
        let h = Hparams::from_gguf(&file).expect("its header parses");
        assert_eq!(h.n_vocab, 248_320);
        h.contract()
            .validate(&file)
            .expect("every tensor a forward pass reads is present with its width");
    }
}
