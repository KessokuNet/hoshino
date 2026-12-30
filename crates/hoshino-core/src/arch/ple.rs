//! qwen4exp per-layer n-gram embedding, on the host.
//!
//! One layer (the file's `qwen4exp.ple.layers`) adds a hashed view of the
//! recent tokens onto the widened residual, before that layer's mix. The
//! table is tens of gigabytes and a token reads `n_heads` rows of it, so the
//! table stays mapped and only those rows are dequantized. The hash, the
//! signed-sqrt gate and the dilated depthwise conv are the reference's
//! `build_inp_ple` and `build_ple`.

use hoshino_gguf::loader::{GgufFile, Mapped};
use hoshino_num::dequant_row;
use serde_json::Value;
use std::collections::BTreeMap;

use super::qwen4exp::Hparams;

/// The PLE weights of the one layer that carries them, plus the mapped table.
pub struct Ple {
    n_embd: usize,
    hc: usize,
    n_gram: usize,
    per_gram: usize,
    kern: usize,
    eps: f32,
    eos: u32,
    multipliers: Vec<u64>,
    offsets: Vec<u64>,
    vocabs: Vec<u64>,
    /// `per_layer_token_embd.scale` when the table is stored scaled; 1 otherwise.
    scale: f32,
    table: Mapped,
    table_rows: usize,
    row_bytes: usize,
    head_dim: usize,
    kind: u32,
    /// `[hc * n_embd, n_embd]`, row-major.
    key: Vec<f32>,
    /// `[n_embd, n_embd]`, row-major.
    value: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[hc * n_embd, kern]`, channel-major: tap `k` of channel `c` is at
    /// `c * kern + k`.
    conv: Vec<f32>,
}

impl Ple {
    /// Load the PLE block of `layer`. The reference keeps one set of hash
    /// constants, so a file with several PLE layers is refused.
    pub fn load(file: &GgufFile, layer: usize, hp: &Hparams) -> Result<Self, String> {
        if hp.ple_layers.len() != 1 || hp.ple_layers[0] != layer {
            return Err(format!(
                "qwen4exp PLE is supported on exactly one layer, the header lists {:?}, this load asked for {layer}",
                hp.ple_layers
            ));
        }
        if layer >= hp.recurrent.len() || !hp.recurrent[layer] {
            return Err(format!("PLE layer {layer} is not a linear attention layer"));
        }
        let md = &file.metadata;
        let n_gram = need_usize(md, "qwen4exp.ple.ngram_size")?;
        let per_gram = need_usize(md, "qwen4exp.ple.heads_per_ngram")?;
        let kern = need_usize(md, "qwen4exp.ple.conv_kernel")?;
        let eos = need_u32(md, "qwen4exp.ple.eos_token_id")?;
        if n_gram < 2 || per_gram == 0 || kern == 0 || hp.pli_dim == 0 {
            return Err(format!(
                "PLE geometry is empty: ngram {n_gram}, heads per ngram {per_gram}, conv {kern}, head dim {}",
                hp.pli_dim
            ));
        }
        let n_heads = (n_gram - 1) * per_gram;
        if hp.pli_dim * n_heads != hp.n_embd {
            return Err(format!(
                "PLE heads {n_heads} of {} do not cover the hidden width {}",
                hp.pli_dim, hp.n_embd
            ));
        }
        let multipliers = u64_array(md, "qwen4exp.ple.layer_multipliers")?;
        let offsets = u64_array(md, "qwen4exp.ple.head_offsets")?;
        let vocabs = u64_array(md, "qwen4exp.ple.head_vocab_sizes")?;
        if multipliers.len() != n_gram || offsets.len() != n_heads || vocabs.len() != n_heads {
            return Err(format!(
                "PLE hash tables have {} multipliers, {} offsets and {} vocab sizes, \
                 ngram {n_gram} needs {n_heads} heads",
                multipliers.len(),
                offsets.len(),
                vocabs.len()
            ));
        }

        let table_info = file
            .tensor("per_layer_token_embd.weight")
            .ok_or("per_layer_token_embd.weight not found")?;
        if table_info.shape.first().copied() != Some(hp.pli_dim as u64)
            || table_info.shape.len() < 2
        {
            return Err(format!(
                "per_layer_token_embd.weight has shape {:?}, the head dim is {}",
                table_info.shape, hp.pli_dim
            ));
        }
        let table_rows = *table_info.shape.last().unwrap() as usize;
        let row_bytes = hoshino_num::row_bytes(table_info.kind, hp.pli_dim).ok_or_else(|| {
            format!(
                "per_layer_token_embd.weight kind {} has no row size",
                table_info.kind
            )
        })?;
        // The gather index is an int32 in the reference, and a head whose range
        // does not fit one is a broken file, not a row to clamp.
        let limit = i32::MAX as u64;
        for h in 0..n_heads {
            let end = offsets[h]
                .checked_add(vocabs[h])
                .ok_or_else(|| format!("PLE head {h} range overflows"))?;
            if vocabs[h] == 0 || offsets[h] > limit || vocabs[h] > limit || end > limit {
                return Err(format!(
                    "PLE head {h} range does not fit the int32 row index"
                ));
            }
            if end as usize > table_rows {
                return Err(format!(
                    "PLE head {h} spans rows {}..{end}, the table has {table_rows}",
                    offsets[h]
                ));
            }
        }

        let hcw = hp.hc * hp.n_embd;
        let p = format!("blk.{layer}");
        let key = dense_matrix(file, &format!("{p}.ple_key.weight"), hp.n_embd, hcw)?;
        let value = dense_matrix(file, &format!("{p}.ple_value.weight"), hp.n_embd, hp.n_embd)?;
        let norm_key = dense_flat(file, &format!("{p}.ple_norm_key.weight"), hcw)?;
        let norm_query = dense_flat(file, &format!("{p}.ple_norm_query.weight"), hcw)?;
        let norm_conv = dense_flat(file, &format!("{p}.ple_norm_conv.weight"), hcw)?;
        let conv = dense_matrix(file, &format!("{p}.ple_conv1d.weight"), kern, hcw)?;

        let scale = match file.tensor("per_layer_token_embd.scale") {
            None => 1.0,
            Some(info) => {
                let bytes = file.read_tensor_bytes_at(info)?;
                if info.kind != hoshino_num::ggml::F32 || bytes.len() < 4 {
                    return Err(format!(
                        "per_layer_token_embd.scale must be one F32, kind {} is {} bytes",
                        info.kind,
                        bytes.len()
                    ));
                }
                f32::from_le_bytes(bytes[..4].try_into().unwrap())
            }
        };

        Ok(Self {
            n_embd: hp.n_embd,
            hc: hp.hc,
            n_gram,
            per_gram,
            kern,
            eps: hp.eps,
            eos,
            multipliers,
            offsets,
            vocabs,
            scale,
            table: file.map_at(table_info.offset, table_info.size)?,
            table_rows,
            row_bytes,
            head_dim: hp.pli_dim,
            kind: table_info.kind,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv,
        })
    }

    #[cfg(test)]
    fn rows_for_test(&self, token: u32, prev: &[u32]) -> Result<Vec<u32>, String> {
        row_ids(
            token,
            prev,
            self.n_gram,
            self.per_gram,
            self.eos,
            &self.multipliers,
            &self.offsets,
            &self.vocabs,
        )
    }

    /// Conv-history length: `(kernel - 1) * ngram` steps of the widened residual.
    pub fn history_elems(&self) -> usize {
        (self.kern - 1) * self.n_gram * self.hc * self.n_embd
    }

    /// Add this layer's PLE onto `hidden` (`[hc * n_embd]`, stream-major).
    ///
    /// `prev` is the tokens already consumed, oldest first. `state` is the conv
    /// history from [`Self::history_elems`], oldest step first, and is shifted
    /// to include this token's normalized value.
    pub fn apply(
        &self,
        hidden: &mut [f32],
        token: u32,
        prev: &[u32],
        state: &mut [f32],
    ) -> Result<(), String> {
        let ids = row_ids(
            token,
            prev,
            self.n_gram,
            self.per_gram,
            self.eos,
            &self.multipliers,
            &self.offsets,
            &self.vocabs,
        )?;
        let emb = tracing::trace_span!("ple_gather").in_scope(|| self.gather(&ids))?;
        let (key, value) = tracing::trace_span!("ple_proj").in_scope(|| self.proj(&emb));
        tracing::trace_span!("ple_apply").in_scope(|| {
            apply_ple_proj(
                hidden,
                &key,
                &value,
                &self.norm_key,
                &self.norm_query,
                &self.norm_conv,
                &self.conv,
                state,
                self.n_embd,
                self.hc,
                self.kern,
                self.n_gram,
                self.eps,
            )
        })
    }

    /// Host key/value projection of one embedding: `key` is `[hc * n_embd]`,
    /// `value` is `[n_embd]`. The batched prefill path replaces these two GEMVs
    /// with one GPU GEMM over every prompt token and feeds the results to
    /// [`Self::apply_proj`].
    fn proj(&self, emb: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let hcw = self.hc * self.n_embd;
        let mut key = vec![0.0f32; hcw];
        matvec(&self.key, emb, &mut key, hcw, self.n_embd);
        let mut value = vec![0.0f32; self.n_embd];
        matvec(&self.value, emb, &mut value, self.n_embd, self.n_embd);
        (key, value)
    }

    /// `[hc * n_embd, n_embd]` key-projection weight, host row-major.
    pub fn key_weight(&self) -> &[f32] {
        &self.key
    }

    /// `[n_embd, n_embd]` value-projection weight, host row-major.
    pub fn value_weight(&self) -> &[f32] {
        &self.value
    }

    pub fn hc_width(&self) -> usize {
        self.hc * self.n_embd
    }

    /// The gathered PLE embedding for one prompt token.
    pub fn gather_token(&self, token: u32, prev: &[u32]) -> Result<Vec<f32>, String> {
        let ids = row_ids(
            token,
            prev,
            self.n_gram,
            self.per_gram,
            self.eos,
            &self.multipliers,
            &self.offsets,
            &self.vocabs,
        )?;
        self.gather(&ids)
    }

    /// Apply PLE from precomputed `key_raw` `[hc * n_embd]` and `value_raw`
    /// `[n_embd]` projections, skipping the two GEMVs.
    pub fn apply_proj(
        &self,
        hidden: &mut [f32],
        key_raw: &[f32],
        value_raw: &[f32],
        state: &mut [f32],
    ) -> Result<(), String> {
        apply_ple_proj(
            hidden,
            key_raw,
            value_raw,
            &self.norm_key,
            &self.norm_query,
            &self.norm_conv,
            &self.conv,
            state,
            self.n_embd,
            self.hc,
            self.kern,
            self.n_gram,
            self.eps,
        )
    }

    fn gather(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let bytes = self.table.as_slice();
        let mut emb = Vec::with_capacity(self.head_dim * ids.len());
        // The table is tens of gigabytes and each token reads a handful of
        // random rows: start every row's page-in before dequantizing the
        // first, so the reads overlap instead of serializing.
        for &row in ids {
            let start = row as usize * self.row_bytes;
            let _ = self.table.readahead(start, self.row_bytes);
        }
        for &row in ids {
            let row = row as usize;
            if row >= self.table_rows {
                return Err(format!(
                    "PLE row {row} is past the table of {} rows",
                    self.table_rows
                ));
            }
            let start = row * self.row_bytes;
            let packed = bytes
                .get(start..start + self.row_bytes)
                .ok_or_else(|| format!("PLE row {row} runs past the mapped table"))?;
            let mut got = dequant_row(self.kind, packed, self.head_dim)?;
            if self.scale != 1.0 {
                for v in &mut got {
                    *v *= self.scale;
                }
            }
            emb.extend(got);
        }
        Ok(emb)
    }
}

/// One token's table rows. `prev` is oldest first; a missing predecessor, and
/// every predecessor at or before an EOS, reads as EOS. The token's own EOS
/// does not cut its context.
fn row_ids(
    token: u32,
    prev: &[u32],
    n_gram: usize,
    per_gram: usize,
    eos: u32,
    multipliers: &[u64],
    offsets: &[u64],
    vocabs: &[u64],
) -> Result<Vec<u32>, String> {
    let n_heads = (n_gram - 1) * per_gram;
    let mut ctx = vec![token; n_gram];
    let mut cut = false;
    for s in 1..n_gram {
        let earlier = if cut {
            None
        } else {
            prev.len().checked_sub(s).map(|i| prev[i])
        };
        ctx[s] = match earlier {
            Some(t) if t != eos => t,
            _ => {
                cut = true;
                eos
            }
        };
    }

    let mut ids = vec![0u32; n_heads];
    for n in 2..=n_gram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            let row = mixed % vocabs[h] + offsets[h];
            ids[h] = u32::try_from(row)
                .map_err(|_| format!("PLE head {h} row {row} does not fit the int32 row index"))?;
        }
    }
    Ok(ids)
}

/// `hidden += gated_value + silu(conv(norm(gated_value)))`, and shift `state`.
///
/// The key/value projections are precomputed and passed in: the single-token
/// decode path fills them with two CPU GEMVs, the batched prefill path runs
/// them as one GPU GEMM over every prompt token before calling here.
fn apply_ple_proj(
    hidden: &mut [f32],
    key_raw: &[f32],
    value_raw: &[f32],
    norm_key: &[f32],
    norm_query: &[f32],
    norm_conv: &[f32],
    conv_w: &[f32],
    state: &mut [f32],
    n_embd: usize,
    hc: usize,
    kern: usize,
    dilation: usize,
    eps: f32,
) -> Result<(), String> {
    let hcw = hc * n_embd;
    if hidden.len() != hcw || key_raw.len() != hcw || value_raw.len() != n_embd {
        return Err(format!(
            "PLE reads a residual of {hcw}, key of {hcw}, value of {n_embd}, got {} {} {}",
            hidden.len(),
            key_raw.len(),
            value_raw.len()
        ));
    }
    let hist = (kern - 1) * dilation;
    if state.len() != hist * hcw {
        return Err(format!(
            "PLE conv history is {} long, this layer keeps {}",
            state.len(),
            hist * hcw
        ));
    }

    let key = grouped_rms(key_raw, norm_key, hc, n_embd, eps);
    let value = value_raw;
    let query = grouped_rms(hidden, norm_query, hc, n_embd, eps);

    let mut gated = vec![0.0f32; hcw];
    let inv_width = 1.0 / (n_embd as f32).sqrt();
    for s in 0..hc {
        let base = s * n_embd;
        let mut dot = 0.0f32;
        for d in 0..n_embd {
            dot += key[base + d] * query[base + d];
        }
        let gate = signed_sqrt_gate(dot * inv_width);
        for d in 0..n_embd {
            gated[base + d] = value[d] * gate;
        }
    }
    let normalized = grouped_rms(&gated, norm_conv, hc, n_embd, eps);

    // out[c] = sum_k w[k, c] * x[c, now - (K-1-k)*dilation], history prepended,
    // which lands tap k on padded step k*dilation.
    let mut conv = vec![0.0f32; hcw];
    for c in 0..hcw {
        let mut acc = 0.0f32;
        for k in 0..kern {
            let t = k * dilation;
            let x = if t < hist {
                state[t * hcw + c]
            } else {
                normalized[c]
            };
            acc += conv_w[c * kern + k] * x;
        }
        conv[c] = silu(acc);
    }
    for i in 0..hcw {
        hidden[i] += gated[i] + conv[i];
    }
    if hist > 0 {
        state.copy_within(hcw.., 0);
        state[(hist - 1) * hcw..].copy_from_slice(&normalized);
    }
    Ok(())
}

/// `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`. A zero dot is `sigmoid(0)`.
fn signed_sqrt_gate(s: f32) -> f32 {
    let sign = if s > 0.0 {
        1.0
    } else if s < 0.0 {
        -1.0
    } else {
        0.0
    };
    let mag = s.abs().max(1e-6).sqrt();
    sigmoid(sign * mag)
}

fn grouped_rms(x: &[f32], norm: &[f32], hc: usize, ne: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; hc * ne];
    for s in 0..hc {
        let base = s * ne;
        let mut sum = 0.0f32;
        for i in 0..ne {
            sum += x[base + i] * x[base + i];
        }
        let inv = 1.0 / (sum / ne as f32 + eps).sqrt();
        for i in 0..ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
        }
    }
    out
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    hoshino_num::simd::matvec_f32_par(w, x, out, rows, cols);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn need_usize(md: &BTreeMap<String, Value>, key: &str) -> Result<usize, String> {
    let v = need_u64(md, key)?;
    usize::try_from(v).map_err(|_| format!("{key} = {v} does not fit usize"))
}

fn need_u32(md: &BTreeMap<String, Value>, key: &str) -> Result<u32, String> {
    let v = need_u64(md, key)?;
    u32::try_from(v).map_err(|_| format!("{key} = {v} does not fit u32"))
}

fn need_u64(md: &BTreeMap<String, Value>, key: &str) -> Result<u64, String> {
    md.get(key)
        .and_then(json_u64)
        .ok_or_else(|| format!("{key} is missing or not an integer"))
}

fn u64_array(md: &BTreeMap<String, Value>, key: &str) -> Result<Vec<u64>, String> {
    md.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is missing or not an array"))?
        .iter()
        .map(|v| json_u64(v).ok_or_else(|| format!("{key} holds a non-integer")))
        .collect()
}

fn json_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

/// `[cols, rows]` in file order, which is row-major `[rows, cols]` once dequantized.
fn dense_matrix(file: &GgufFile, name: &str, cols: usize, rows: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    if info.shape.first().copied() != Some(cols as u64) {
        return Err(format!(
            "{name} has shape {:?}, the reduction dim is {cols}",
            info.shape
        ));
    }
    let elems: u64 = info.shape.iter().product();
    if elems != (rows * cols) as u64 {
        return Err(format!(
            "{name} holds {elems} elements, expected {} by {cols}",
            rows
        ));
    }
    let bytes = file.read_tensor_bytes_at(info)?;
    let mut out = dequant_row(info.kind, &bytes, rows * cols)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

fn dense_flat(file: &GgufFile, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let elems: u64 = info.shape.iter().product();
    if elems != n as u64 {
        return Err(format!("{name} holds {elems} elements, expected {n}"));
    }
    let bytes = file.read_tensor_bytes_at(info)?;
    let mut out = dequant_row(info.kind, &bytes, n)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(token: u32, prev: &[u32]) -> Vec<u32> {
        row_ids(
            token,
            prev,
            3,
            2,
            99,
            &[3, 5, 7],
            &[0, 10, 20, 30],
            &[7, 7, 7, 7],
        )
        .unwrap()
    }

    #[test]
    fn the_hash_mixes_the_window_and_an_eos_cuts_only_behind_itself() {
        // token 4, predecessors 2 then 1 (oldest first). n=2 uses (4, 2);
        // n=3 uses (4, 2, 1).
        assert_eq!(ids(4, &[1, 2]), vec![6, 16, 21, 31]);
        // Nothing before the first token reads as EOS, and that cuts the rest.
        assert_eq!(ids(4, &[]), vec![0, 10, 20, 30]);
        // The current token being EOS does not discard its own predecessors:
        // 99*3 % 7 = 3, then ^ 2*5 = 13 -> 6, then ^ 1*7 = 10 -> 12.
        assert_eq!(ids(99, &[2, 1]), vec![6, 16, 23, 33]);
        assert_ne!(ids(99, &[2, 1]), ids(99, &[]));
    }

    /// Zero key weights make the dot zero, so the gate is exactly `sigmoid(0)`
    /// and the added value is half the projected value. The conv tap on the
    /// current step is zero, so the first two steps add nothing from history
    /// and the third adds the silu of the step stored two back.
    #[test]
    fn a_zero_dot_adds_half_the_value_and_the_conv_is_delayed_by_the_dilation() {
        let n_embd = 1;
        let hc = 1;
        let kern = 2;
        let dil = 2;
        let eps = 1e-6;
        let key = [0.0f32];
        let value = [2.0f32];
        let norm = [1.0f32];
        // Tap 0 reads history, tap 1 reads the current step and is weighted 0.
        let conv = [1.0f32, 0.0];
        let mut hidden = [10.0f32];
        let mut state = [0.0f32; 2];
        let step = |hidden: &mut [f32], state: &mut [f32]| {
            apply_ple_proj(
                hidden, &key, &value, &norm, &norm, &norm, &conv, state, n_embd, hc, kern, dil,
                eps,
            )
            .unwrap();
        };
        step(&mut hidden, &mut state);
        assert_eq!(hidden[0], 11.0);
        assert_eq!(state[0], 0.0);
        assert!(state[1] > 0.0, "the normalized value is stored");
        step(&mut hidden, &mut state);
        assert_eq!(hidden[0], 12.0, "one step of history is still the zero pad");
        let before = hidden[0];
        step(&mut hidden, &mut state);
        assert!(
            hidden[0] > before + 1.0,
            "the value stored two steps back comes through the conv, hidden {} -> {}",
            before,
            hidden[0]
        );
    }

    #[test]
    fn the_sign_of_the_dot_moves_the_gate_off_one_half() {
        let eps = 1e-6;
        let norm_q = [1.0f32];
        let norm_conv = [0.0f32];
        let conv = [0.0f32];
        let run = |key: f32| {
            let mut hidden = [1.0f32];
            apply_ple_proj(
                &mut hidden,
                &[key],
                &[2.0],
                &[1.0],
                &norm_q,
                &norm_conv,
                &conv,
                &mut [],
                1,
                1,
                1,
                1,
                eps,
            )
            .unwrap();
            hidden[0] - 1.0
        };
        let zero = run(0.0);
        assert_eq!(zero, 1.0);
        assert!(run(1.0) > zero);
        assert!(run(-1.0) < zero);
        assert!(run(-1.0) > 0.0);
    }

    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_ple_changes_the_residual() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let hp = Hparams::from_gguf(&file).unwrap();
        let ple = Ple::load(&file, 1, &hp).unwrap();
        assert_eq!(ple.rows_for_test(1, &[]).unwrap().len(), 16);
        let mut hidden = vec![0.0f32; hp.hc_width()];
        let mut state = vec![0.0f32; ple.history_elems()];
        ple.apply(&mut hidden, 1, &[], &mut state).unwrap();
        assert!(
            hidden.iter().all(|v| v.is_finite()),
            "the PLE residual is not finite"
        );
        assert!(
            hidden.iter().any(|v| v.abs() > 0.0),
            "the PLE added nothing"
        );
    }
}
