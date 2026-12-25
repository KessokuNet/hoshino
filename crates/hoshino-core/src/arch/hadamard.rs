//! `prism.hadamard` metadata: which activations to transform, and with which signs.
//!
//! The device butterfly lives in `hoshino-kernels`. This module only checks the
//! contract the GGUF declares and uploads the ±1 vectors.

use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_gguf::loader::GgufFile;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

/// Parsed `prism.hadamard` contract, with sign vectors already on the device.
pub struct Hadamard {
    pub block: usize,
    /// Forward transforms multiply by the signs after the butterfly
    /// (`sign_mode = explicit-post`). The embedding inverse always does.
    pub signs_after: bool,
    pub latent_embd: bool,
    /// Version 2 ties the output head to the latent embedding: there is no
    /// `output.weight`, and the head still reads a folded activation.
    pub fold_head: bool,
    /// `(hd, nk, rep)` when `gdn_v_grouped` asks for a permute and it is not
    /// the identity.
    pub gdn: Option<(usize, usize, usize)>,
    pub folded: HashSet<String>,
    signs: BTreeMap<usize, Handle>,
}

impl Hadamard {
    pub fn from_gguf(
        gguf: &GgufFile,
        client: &Client,
        n_layer: usize,
        gdn: (usize, usize, usize),
    ) -> Result<Option<Self>, String> {
        let md = &gguf.metadata;
        if !md.contains_key("prism.hadamard.version") {
            return Ok(None);
        }
        let version = meta_u64(md, "prism.hadamard.version")
            .ok_or("prism.hadamard.version is not an integer")?;
        if version != 1 && version != 2 {
            return Err(format!("unsupported prism.hadamard.version {version}"));
        }
        let transform = meta_str(md, "prism.hadamard.transform")?;
        if transform != "normalized-sylvester-walsh-hadamard" {
            return Err(format!("unsupported prism.hadamard.transform {transform}"));
        }
        let axis = meta_str(md, "prism.hadamard.axis")?;
        if axis != "input-last-dimension" {
            return Err(format!("unsupported prism.hadamard.axis {axis}"));
        }
        let block = meta_u64(md, "prism.hadamard.block_size")
            .ok_or("prism.hadamard.block_size is missing")? as usize;
        if block == 0 || !block.is_power_of_two() || block > hoshino_kernels::hadamard::BLOCK_MAX {
            return Err(format!(
                "invalid prism.hadamard.block_size {block} (max {})",
                hoshino_kernels::hadamard::BLOCK_MAX
            ));
        }
        let sign_mode = meta_str(md, "prism.hadamard.sign_mode")?;
        let (table, signs_after) = match sign_mode {
            "identity" => (BTreeMap::new(), false),
            "explicit" => (sign_table(md, block)?, false),
            "explicit-post" => (sign_table(md, block)?, true),
            other => return Err(format!("unsupported prism.hadamard.sign_mode {other}")),
        };
        let names = meta_strings(md, "prism.hadamard.weight_names")?;
        if names.is_empty() {
            return Err("prism.hadamard.weight_names is empty".into());
        }
        let mut folded = HashSet::new();
        let mut widths = BTreeMap::<usize, ()>::new();
        for name in &names {
            if !folded.insert(name.clone()) {
                return Err(format!("duplicate prism.hadamard weight {name}"));
            }
            let width = tensor_in(gguf, name)?;
            if !width.is_multiple_of(block) {
                return Err(format!(
                    "prism.hadamard block {block} does not divide {width} ({name})"
                ));
            }
            if sign_mode != "identity" && !table.contains_key(&width) {
                return Err(format!(
                    "prism.hadamard has no sign vector for width {width} ({name})"
                ));
            }
            widths.insert(width, ());
        }
        let inverse = meta_strings(md, "prism.hadamard.inverse_weight_names").unwrap_or_default();
        let mut latent_embd = false;
        for name in &inverse {
            if name != "token_embd.weight" {
                return Err(format!(
                    "prism.hadamard inverse weight {name} is not the token embedding"
                ));
            }
            if folded.contains(name) || latent_embd {
                return Err(format!("duplicate prism.hadamard inverse weight {name}"));
            }
            latent_embd = true;
            let width = tensor_in(gguf, name)?;
            if !width.is_multiple_of(block) {
                return Err(format!(
                    "prism.hadamard block {block} does not divide {width} ({name})"
                ));
            }
            if sign_mode != "identity" && !table.contains_key(&width) {
                return Err(format!(
                    "prism.hadamard has no sign vector for width {width} ({name})"
                ));
            }
            widths.insert(width, ());
        }
        let tied = md
            .get("prism.hadamard.tied_output")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if (version == 2) != tied {
            return Err(
                "prism.hadamard version 2 requires tied_output; version 1 forbids it".into(),
            );
        }
        let has_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
        if tied && has_output {
            return Err("prism.hadamard.tied_output requires output.weight to be absent".into());
        }
        if tied && !latent_embd {
            return Err("prism.hadamard.tied_output requires a latent token embedding".into());
        }
        if latent_embd && !has_output && !tied {
            return Err("a tied Hadamard output requires version 2 and tied_output=true".into());
        }
        let gdn_grouped = md
            .get("prism.hadamard.gdn_v_grouped")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let (d_inner, n_v, n_k) = gdn;
        let gdn = if gdn_grouped && folded.iter().any(|n| n.ends_with("ssm_out.weight")) {
            if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) || !d_inner.is_multiple_of(n_v) {
                return Err(format!(
                    "prism.hadamard: bad GDN geometry ({n_v} value heads, {n_k} key heads, {d_inner} wide)"
                ));
            }
            let rep = n_v / n_k;
            (rep > 1).then_some((d_inner / n_v, n_k, rep))
        } else {
            None
        };
        let _ = n_layer;
        let mut signs = BTreeMap::new();
        for &width in widths.keys() {
            let vec = match table.get(&width) {
                Some(v) => v.clone(),
                None => vec![1.0f32; width],
            };
            signs.insert(width, upload(client, &vec));
        }
        Ok(Some(Self {
            block,
            signs_after,
            latent_embd,
            fold_head: tied,
            gdn,
            folded,
            signs,
        }))
    }

    pub fn signs(&self, width: usize) -> Result<&Handle, String> {
        self.signs
            .get(&width)
            .ok_or_else(|| format!("prism.hadamard has no sign vector for width {width}"))
    }
}

fn upload(client: &Client, values: &[f32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn sign_table(
    md: &BTreeMap<String, Value>,
    block: usize,
) -> Result<BTreeMap<usize, Vec<f32>>, String> {
    let widths = meta_ints(md, "prism.hadamard.sign_widths")?;
    let values = meta_ints(md, "prism.hadamard.sign_values")?;
    if widths.is_empty() {
        return Err("prism.hadamard.sign_widths is empty".into());
    }
    let mut table = BTreeMap::new();
    let mut off = 0usize;
    for w in widths {
        if w <= 0 || !(w as usize).is_multiple_of(block) || off + w as usize > values.len() {
            return Err(format!("invalid prism.hadamard sign width {w}"));
        }
        let w = w as usize;
        let vec = values[off..off + w]
            .iter()
            .map(|&v| match v {
                1 => Ok(1.0f32),
                -1 => Ok(-1.0f32),
                _ => Err(format!("prism.hadamard sign values must be +/-1, got {v}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if table.insert(w, vec).is_some() {
            return Err(format!("duplicate prism.hadamard sign width {w}"));
        }
        off += w;
    }
    if off != values.len() {
        return Err("prism.hadamard.sign_values length mismatch".into());
    }
    Ok(table)
}

fn tensor_in(gguf: &GgufFile, name: &str) -> Result<usize, String> {
    gguf.tensor(name)
        .map(|t| t.shape[0] as usize)
        .ok_or_else(|| format!("prism.hadamard weight not found: {name}"))
}

fn meta_str<'a>(md: &'a BTreeMap<String, Value>, key: &str) -> Result<&'a str, String> {
    md.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} is missing or not a string"))
}

fn meta_u64(md: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    md.get(key).and_then(as_u64)
}

fn meta_ints(md: &BTreeMap<String, Value>, key: &str) -> Result<Vec<i64>, String> {
    let arr = md
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{key} is missing or not an array"))?;
    arr.iter()
        .map(|v| as_i64(v).ok_or_else(|| format!("{key} holds a non-integer")))
        .collect()
}

fn meta_strings(md: &BTreeMap<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match md.get(key) {
        None => Ok(Vec::new()),
        Some(v) => v
            .as_array()
            .ok_or_else(|| format!("{key} is not an array"))?
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{key} holds a non-string"))
            })
            .collect(),
    }
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

fn as_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()))
}
