//! Liquid LFM3 (not LFM2). LFM2 is a different stack; this module only loads
//! `general.architecture = lfm3`.
//!
//! A layer is either a gated short convolution or grouped-query attention.
//! Attention layers are full-context or sliding-window, from
//! `attention.head_count_kv` (zero marks a convolution) and
//! `attention.sliding_window_pattern`. The GGUF contract, matching llama.cpp
//! and infr, is interleaved RoPE with `rope_freqs.weight` as per-pair divisors
//! on the full layers. Sliding layers use `rope.freq_base_swa` and divisors of
//! one. Prefill projects a chunk with one matmul per tensor. The convolution
//! state and the KV cache advance inside one kernel per layer.

use crate::{GenReport, ModelArch, StopReason, Token};
use cubecl_runtime::client::Client;
use cubecl_runtime::runtime::Runtime as _;
use cubecl_runtime::server::Handle;
use hoshino_gguf::loader::{GgufFile, metadata_str};
use hoshino_kernels::attention::DecodeScratch;
use hoshino_kernels::ops::Ops;
use hoshino_num::{QuantFormat, dequant_row, row_bytes};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Instant;

type Rt = cubecl::wgpu::WgpuRuntime<cubecl::wgpu::AutoCompiler>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mixer {
    /// `head_count_kv == 0`.
    Conv,
    /// Attention over the whole prefix.
    Full,
    /// Attention over the last `sliding_window` positions, including the current one.
    Window,
}

#[derive(Debug, Clone)]
struct LfmConfig {
    n_layer: usize,
    hidden: usize,
    ffn: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_base: f32,
    rope_base_swa: f32,
    eps: f32,
    window: usize,
    l_cache: usize,
    layers: Vec<Mixer>,
}

struct Weight {
    handle: Handle,
    format: QuantFormat,
    in_dim: usize,
    out_dim: usize,
}

pub struct Lfm3Arch {
    cfg: LfmConfig,
    eos_id: u32,
    inf: Option<Inference>,
}

impl Lfm3Arch {
    pub fn new(gguf: &GgufFile, eos_id: u32) -> Result<Self, String> {
        Ok(Self {
            cfg: parse_lfm3(&gguf.metadata)?,
            eos_id,
            inf: None,
        })
    }

    pub fn setup(
        &mut self,
        gguf: &GgufFile,
        ctx: usize,
        cfg: &crate::TrunkConfig,
    ) -> Result<(), String> {
        self.inf = Some(Inference::load(
            gguf,
            ctx,
            self.eos_id,
            self.cfg.clone(),
            cfg,
        )?);
        Ok(())
    }
}

impl ModelArch for Lfm3Arch {
    fn name(&self) -> &'static str {
        "lfm3"
    }

    fn n_layers(&self) -> usize {
        self.cfg.n_layer
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String> {
        self.inf
            .as_mut()
            .ok_or("arch not set up")?
            .generate(prompt_ids, max_tokens, quiet)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        self.inf
            .as_mut()
            .ok_or("arch not set up")?
            .generate_stream(prompt_ids, options, quiet, on_token)
    }
}

const PREFILL_CHUNK: usize = 256;

/// Token-major scratch for one prefill chunk. The convolution state and the
/// KV write stay in token order; the projections do not.
struct Batch {
    bh: Handle,
    bn: Handle,
    bproj: Handle,
    bmix: Handle,
    bcx: Handle,
    bo: Handle,
    bo2: Handle,
    bmid: Handle,
    bq: Handle,
    bk: Handle,
    bv: Handle,
    bgated: Handle,
    blogits: Handle,
    qact: Handle,
    qscale: Handle,
}

struct Inference {
    client: Client,
    cfg: LfmConfig,
    eos_id: u32,
    ctx: usize,
    vocab: usize,
    sandwich: bool,
    head: String,
    weights: std::collections::HashMap<String, Weight>,
    f32w: std::collections::HashMap<String, Handle>,
    emb_bytes: Vec<u8>,
    emb_kind: u32,
    emb_row: usize,
    hidden: Handle,
    norm: Handle,
    proj: Handle,
    mix: Handle,
    bcx: Handle,
    gate: Handle,
    up: Handle,
    mid: Handle,
    q: Handle,
    k: Handle,
    v: Handle,
    qn: Handle,
    kn: Handle,
    attn: Handle,
    gated: Handle,
    gate_logits: Handle,
    scores: Handle,
    logits: Handle,
    qact: Handle,
    qscale: Handle,
    tok_out: Handle,
    argmax_vals: Handle,
    argmax_idxs: Handle,
    prefix: Option<crate::prefix::Cache>,
    kv: std::collections::HashMap<usize, (Handle, Handle)>,
    conv: std::collections::HashMap<usize, Handle>,
    rope_full: Option<Handle>,
    rope_swa: Option<Handle>,
    attn_scratch: DecodeScratch,
    stepped: crate::stepped::Stepped,
    ids: Handle,
    batch: Batch,
    kv_ops: u64,
    chunks: usize,
}

fn alloc_f32(client: &Client, n: usize) -> Handle {
    client.empty(n * std::mem::size_of::<f32>())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn matvec_format(fmt: QuantFormat) -> bool {
    matches!(
        fmt,
        QuantFormat::F32
            | QuantFormat::Q4_0
            | QuantFormat::Q8_0
            | QuantFormat::Q4_K
            | QuantFormat::Q5_K
            | QuantFormat::Q6_K
    )
}

/// Norms, RoPE divisors and the depthwise kernel are tiny next to the
/// projections, and the kernels that read them take f32. Everything else stays
/// packed for `Ops::matvec`.
fn host_f32_tensor(name: &str) -> bool {
    name.ends_with("norm.weight")
        || name == "rope_freqs.weight"
        || name.ends_with("shortconv.conv.weight")
}

fn dequant_matrix(
    kind: u32,
    bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, String> {
    let row = row_bytes(kind, in_dim)
        .ok_or_else(|| format!("ggml kind {kind} cannot pack a row of {in_dim}"))?;
    let need = row.saturating_mul(out_dim);
    if bytes.len() < need {
        return Err(format!(
            "matrix {out_dim}x{in_dim} needs {need} bytes, got {}",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(out_dim * in_dim);
    for r in 0..out_dim {
        let start = r * row;
        out.extend(dequant_row(kind, &bytes[start..start + row], in_dim)?);
    }
    Ok(out)
}

impl Inference {
    fn load(
        gguf: &GgufFile,
        ctx: usize,
        eos_id: u32,
        cfg: LfmConfig,
        trunk_cfg: &crate::TrunkConfig,
    ) -> Result<Self, String> {
        if ctx == 0 {
            return Err("context length must be at least 1".into());
        }
        if gguf.metadata.contains_key("prism.hadamard.version") {
            return Err(
                "weights are stored in a folded Hadamard basis (prism.hadamard); the PQ2_0 kernel does not apply that activation transform yet"
                    .into(),
            );
        }
        let client = Rt::client(&cubecl::wgpu::WgpuDevice::default());

        let mut weights = std::collections::HashMap::new();
        let mut f32w = std::collections::HashMap::new();
        let mut emb_bytes = Vec::new();
        let mut emb_kind = 0u32;
        let mut emb_row = 0usize;
        let mut vocab = 0usize;

        for t in &gguf.tensors {
            let bytes = gguf.read_tensor_bytes_at(t)?;
            let bytes = bytes.as_slice();
            let in_dim = t.shape.first().copied().unwrap_or(0) as usize;
            let out_dim = t.shape.get(1).copied().unwrap_or(1) as usize;
            if in_dim == 0 {
                return Err(format!("tensor {} has an empty leading dimension", t.name));
            }
            if t.name == "token_embd.weight" {
                if in_dim != cfg.hidden {
                    return Err(format!(
                        "token_embd in_dim {in_dim} != hidden {}",
                        cfg.hidden
                    ));
                }
                emb_row = row_bytes(t.kind, in_dim).ok_or_else(|| {
                    format!("token_embd kind {} cannot pack hidden {in_dim}", t.kind)
                })?;
                emb_bytes = bytes.to_vec();
                emb_kind = t.kind;
                vocab = out_dim;
            }
            if host_f32_tensor(&t.name) {
                check_f32_shape(&cfg, &t.name, in_dim, out_dim)?;
                let flat = dequant_matrix(t.kind, bytes, in_dim, out_dim)?;
                f32w.insert(t.name.clone(), client.create_from_slice(&f32_bytes(&flat)));
                continue;
            }
            let fmt = QuantFormat::from_kind(t.kind)
                .ok_or_else(|| format!("tensor {} has unsupported kind {}", t.name, t.kind))?;
            if fmt == QuantFormat::PQ2_0 {
                return Err(format!(
                    "tensor {} is PQ2_0, which this architecture does not run",
                    t.name
                ));
            }
            if matvec_format(fmt) && (fmt == QuantFormat::F32 || in_dim.is_multiple_of(32)) {
                let mut padded = bytes.to_vec();
                padded.extend_from_slice(&[0u8; 4]);
                weights.insert(
                    t.name.clone(),
                    Weight {
                        handle: client.create_from_slice(&padded),
                        format: fmt,
                        in_dim,
                        out_dim,
                    },
                );
            } else {
                let flat = dequant_matrix(t.kind, bytes, in_dim, out_dim)?;
                weights.insert(
                    t.name.clone(),
                    Weight {
                        handle: client.create_from_slice(&f32_bytes(&flat)),
                        format: QuantFormat::F32,
                        in_dim,
                        out_dim,
                    },
                );
            }
        }

        if emb_bytes.is_empty() {
            return Err("missing tensor token_embd.weight".into());
        }
        let head = if weights.contains_key("output.weight") {
            "output.weight".to_string()
        } else {
            "token_embd.weight".to_string()
        };
        let head_w = weights
            .get(&head)
            .ok_or_else(|| format!("missing tensor {head}"))?;
        if head_w.in_dim != cfg.hidden || head_w.out_dim != vocab {
            return Err(format!(
                "{head} is {}x{}, expected {vocab}x{}",
                head_w.out_dim, head_w.in_dim, cfg.hidden
            ));
        }
        let sandwich = f32w.contains_key("blk.0.post_attention_norm.weight");
        require_tensors(&cfg, &weights, &f32w, sandwich)?;
        let arch = format!(
            "lfm3 hidden={} ffn={} layers={} heads={} kv={} hd={} rope={} window={} lcache={} mixers={:?}",
            cfg.hidden,
            cfg.ffn,
            cfg.n_layer,
            cfg.n_heads,
            cfg.n_kv,
            cfg.head_dim,
            cfg.rope_dim,
            cfg.window,
            cfg.l_cache,
            cfg.layers,
        );
        let prefix = crate::prefix::Cache::open(&gguf.path, gguf, &arch, &trunk_cfg.prefix);

        let pairs = cfg.rope_dim / 2;
        let rope_full = if cfg.layers.contains(&Mixer::Full) {
            Some(
                f32w.get("rope_freqs.weight")
                    .ok_or("full attention layers need rope_freqs.weight")?
                    .clone(),
            )
        } else {
            None
        };
        let rope_swa = if cfg.layers.contains(&Mixer::Window) {
            Some(client.create_from_slice(&f32_bytes(&vec![1.0f32; pairs])))
        } else {
            None
        };

        let mut kv = std::collections::HashMap::new();
        let mut conv = std::collections::HashMap::new();
        let kv_len = ctx * cfg.n_kv * cfg.head_dim;
        let conv_len = (cfg.l_cache - 1) * cfg.hidden;
        for (il, kind) in cfg.layers.iter().enumerate() {
            match kind {
                Mixer::Conv => {
                    let h = alloc_f32(&client, conv_len);
                    Ops::zero(&client, &h, conv_len);
                    conv.insert(il, h);
                }
                Mixer::Full | Mixer::Window => {
                    let k = alloc_f32(&client, kv_len);
                    let v = alloc_f32(&client, kv_len);
                    Ops::zero(&client, &k, kv_len);
                    Ops::zero(&client, &v, kv_len);
                    kv.insert(il, (k, v));
                }
            }
        }

        let h = cfg.hidden;
        let ffn = cfg.ffn;
        let q_len = cfg.n_heads * cfg.head_dim;
        let kv_row = cfg.n_kv * cfg.head_dim;
        let act = ffn.max(h).max(q_len);
        if !act.is_multiple_of(32) {
            return Err(format!(
                "activation length {act} is not a multiple of 32, so it cannot be Q8-quantized"
            ));
        }
        let chunks = vocab.min(256);
        let n_heads = cfg.n_heads;
        let c = &client;
        if !ffn.is_multiple_of(32) {
            return Err(format!(
                "ffn {ffn} is not a multiple of 32, so a chunk cannot be Q8-quantized"
            ));
        }
        let chunk = PREFILL_CHUNK;
        let batch = Batch {
            bh: alloc_f32(c, chunk * h),
            bn: alloc_f32(c, chunk * h),
            bproj: alloc_f32(c, chunk * h),
            bmix: alloc_f32(c, chunk * h),
            bcx: alloc_f32(c, chunk * 3 * h),
            bo: alloc_f32(c, chunk * ffn),
            bo2: alloc_f32(c, chunk * ffn),
            bmid: alloc_f32(c, chunk * ffn),
            bq: alloc_f32(c, chunk * q_len),
            bk: alloc_f32(c, chunk * kv_row),
            bv: alloc_f32(c, chunk * kv_row),
            bgated: alloc_f32(c, chunk * q_len),
            blogits: alloc_f32(c, chunk * n_heads),
            qact: alloc_f32(c, chunk * ffn),
            qscale: alloc_f32(c, chunk * (ffn / 32)),
        };
        let ids = client.empty(ctx * 4);
        tracing::info!(
            layers = cfg.n_layer,
            hidden = h,
            ffn,
            heads = cfg.n_heads,
            kv = cfg.n_kv,
            window = cfg.window,
            l_cache = cfg.l_cache,
            vocab,
            sandwich,
            "loaded lfm3"
        );
        Ok(Self {
            client: client.clone(),
            cfg,
            eos_id,
            ctx,
            vocab,
            sandwich,
            head,
            weights,
            f32w,
            emb_bytes,
            emb_kind,
            emb_row,
            hidden: alloc_f32(c, h),
            norm: alloc_f32(c, h),
            proj: alloc_f32(c, h),
            mix: alloc_f32(c, h),
            bcx: alloc_f32(c, 3 * h),
            gate: alloc_f32(c, ffn),
            up: alloc_f32(c, ffn),
            mid: alloc_f32(c, ffn),
            q: alloc_f32(c, q_len),
            k: alloc_f32(c, kv_row),
            v: alloc_f32(c, kv_row),
            qn: alloc_f32(c, q_len),
            kn: alloc_f32(c, kv_row),
            attn: alloc_f32(c, q_len),
            gated: alloc_f32(c, q_len),
            gate_logits: alloc_f32(c, n_heads.max(1)),
            scores: alloc_f32(c, n_heads * ctx),
            logits: alloc_f32(c, vocab),
            qact: alloc_f32(c, act),
            qscale: alloc_f32(c, act / 32),
            tok_out: client.create_from_slice(&[0u8; 4]),
            argmax_vals: alloc_f32(c, chunks),
            argmax_idxs: alloc_f32(c, chunks),
            prefix,
            kv,
            conv,
            rope_full,
            rope_swa,
            attn_scratch: DecodeScratch::new(),
            stepped: Default::default(),
            ids,
            batch,
            kv_ops: 0,
            chunks,
        })
    }

    fn reset_state(&mut self) {
        let c = &self.client;
        // Only the positions the live state covered were written; clearing the
        // whole window costs a full-pool memset per request.
        let covered = self.stepped.len().next_multiple_of(32).min(self.ctx);
        let kv_len = covered * self.cfg.n_kv * self.cfg.head_dim;
        for (k, v) in self.kv.values() {
            if kv_len > 0 {
                Ops::zero(c, k, kv_len);
                Ops::zero(c, v, kv_len);
            }
        }
        let conv_len = (self.cfg.l_cache - 1) * self.cfg.hidden;
        for state in self.conv.values() {
            Ops::zero(c, state, conv_len);
        }
        self.kv_ops = 0;
        self.stepped.clear();
    }

    fn linear(&self, name: &str, x: &Handle, out: &Handle) -> Result<(), String> {
        let w = self
            .weights
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let c = &self.client;
        if w.format == QuantFormat::F32 {
            Ops::matvec(
                c,
                w.format,
                &w.handle,
                x,
                &self.qscale,
                out,
                w.out_dim,
                w.in_dim,
            );
        } else {
            Ops::quantize_q8(c, x, &self.qact, &self.qscale, w.in_dim);
            Ops::matvec(
                c,
                w.format,
                &w.handle,
                &self.qact,
                &self.qscale,
                out,
                w.out_dim,
                w.in_dim,
            );
        }
        Ok(())
    }

    fn rms(&self, x: &Handle, name: &str, out: &Handle, n: usize) -> Result<(), String> {
        let w = self
            .f32w
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        Ops::rms_norm_heads(&self.client, x, w, out, 1, n, n, self.cfg.eps);
        Ok(())
    }

    fn rms_rows(
        &self,
        x: &Handle,
        name: &str,
        out: &Handle,
        rows: usize,
        dim: usize,
    ) -> Result<(), String> {
        let w = self
            .f32w
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        Ops::rms_norm_heads(&self.client, x, w, out, rows, dim, dim, self.cfg.eps);
        Ok(())
    }

    /// One projection for `count` token-major activations. Q4_K, Q5_K and Q6_K
    /// use the shared tile; the packed matrix stays in VRAM.
    fn project(&self, name: &str, act: &Handle, out: &Handle, count: usize) -> Result<(), String> {
        let (fmt, handle, out_dim, in_dim) = {
            let w = self
                .weights
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            (w.format, w.handle.clone(), w.out_dim, w.in_dim)
        };
        let c = &self.client;
        match fmt {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K
                if Ops::prefill_gemm_covers(out_dim, in_dim, count) =>
            {
                Ops::kq_fma(c, fmt, &handle, act, out, out_dim, in_dim, count);
            }
            QuantFormat::Q4_K
            | QuantFormat::Q5_K
            | QuantFormat::Q6_K
            | QuantFormat::Q8_0
            | QuantFormat::Q4_0 => {
                Ops::quantize_q8(c, act, &self.batch.qact, &self.batch.qscale, count * in_dim);
                Ops::matmul(
                    c,
                    fmt,
                    &handle,
                    &self.batch.qact,
                    &self.batch.qscale,
                    out,
                    out_dim,
                    in_dim,
                    count,
                );
            }
            QuantFormat::F32 => {
                for t in 0..count {
                    Ops::copy_f32(c, act, t * in_dim, &self.mix, 0, in_dim);
                    Ops::matvec(
                        c,
                        fmt,
                        &handle,
                        &self.mix,
                        &self.qscale,
                        &self.proj,
                        out_dim,
                        in_dim,
                    );
                    Ops::copy_f32(c, &self.proj, 0, out, t * out_dim, out_dim);
                }
            }
            other => return Err(format!("{name}: no prefill matmul for {}", other.name)),
        }
        Ok(())
    }

    fn set_ids(&mut self, ids: &[u32]) {
        let mut bytes = Vec::with_capacity(self.ctx * 4);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        bytes.resize(self.ctx * 4, 0);
        self.ids = self.client.create_from_slice(&bytes);
    }

    fn read_f32(&self, handle: &Handle, n: usize) -> Result<Vec<f32>, String> {
        let bytes: Vec<u8> = self
            .client
            .read_one(handle.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        if bytes.len() < n * 4 {
            return Err(format!(
                "device buffer has {} bytes, need {}",
                bytes.len(),
                n * 4
            ));
        }
        Ok(bytes[..n * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn write_f32_prefix(
        &self,
        handle: &Handle,
        total_elems: usize,
        vals: &[f32],
    ) -> Result<(), String> {
        if vals.len() > total_elems {
            return Err(format!(
                "prefix write {} exceeds buffer {total_elems}",
                vals.len()
            ));
        }
        let sub = handle
            .clone()
            .offset_start(0)
            .offset_end(((total_elems - vals.len()) * 4) as u64);
        self.client
            .write(&sub, cubecl::bytes::Bytes::from_bytes_vec(f32_bytes(vals)));
        Ok(())
    }

    fn restore_prefix(&mut self, ids: &[u32]) -> Option<usize> {
        let found = {
            let cache = self.prefix.as_mut()?;
            cache.longest(ids)
        };
        let (n, snap) = found?;
        if let Err(e) = self.write_snapshot(&snap, ids) {
            tracing::warn!(error = %e, "prefix restore failed");
            self.reset_state();
            return None;
        }
        tracing::debug!(tokens = n, "prefix cache hit");
        self.stepped.set(&ids[..n]);
        Some(n)
    }

    fn write_snapshot(
        &mut self,
        snap: &crate::prefix::Snapshot,
        ids: &[u32],
    ) -> Result<(), String> {
        let n = snap.n_tokens as usize;
        if n > ids.len() {
            return Err(format!("prefix is {n} tokens, prompt is {}", ids.len()));
        }
        let row = self.cfg.n_kv * self.cfg.head_dim;
        let kv_total = self.ctx * row;
        let mut kv_layers: Vec<usize> = self.kv.keys().copied().collect();
        kv_layers.sort();
        for il in kv_layers {
            let k = snap.kv_k(il)?;
            let v = snap.kv_v(il)?;
            if k.len() != n * row || v.len() != n * row {
                return Err(format!("kv layer {il} has the wrong prefix length"));
            }
            let (kh, vh) = &self.kv[&il];
            self.write_f32_prefix(kh, kv_total, &k)?;
            self.write_f32_prefix(vh, kv_total, &v)?;
        }
        let conv_len = (self.cfg.l_cache - 1) * self.cfg.hidden;
        let mut conv_layers: Vec<usize> = self.conv.keys().copied().collect();
        conv_layers.sort();
        for il in conv_layers {
            let ring = snap.conv(il)?;
            if ring.len() != conv_len {
                return Err(format!("conv layer {il} has the wrong length"));
            }
            self.write_f32_prefix(&self.conv[&il], conv_len, &ring)?;
        }
        let tok = snap.token()?;
        self.tok_out = self.client.create_from_slice(&tok.to_le_bytes());
        Ok(())
    }

    fn capture_prefix(&self, n_tokens: usize) -> Result<crate::prefix::Capture, String> {
        let row = self.cfg.n_kv * self.cfg.head_dim;
        let mut kv_layers: Vec<usize> = self.kv.keys().copied().collect();
        kv_layers.sort();
        let mut kv_k = Vec::with_capacity(kv_layers.len());
        let mut kv_v = Vec::with_capacity(kv_layers.len());
        for il in kv_layers {
            let (k, v) = &self.kv[&il];
            kv_k.push((il, self.read_f32(k, n_tokens * row)?));
            kv_v.push((il, self.read_f32(v, n_tokens * row)?));
        }
        let conv_len = (self.cfg.l_cache - 1) * self.cfg.hidden;
        let mut conv_layers: Vec<usize> = self.conv.keys().copied().collect();
        conv_layers.sort();
        let mut conv = Vec::with_capacity(conv_layers.len());
        for il in conv_layers {
            conv.push((il, self.read_f32(&self.conv[&il], conv_len)?));
        }
        Ok(crate::prefix::Capture {
            n_tokens,
            kv_k,
            kv_v,
            gdn: Vec::new(),
            conv,
            idx_k: Vec::new(),
            idx_pos: Vec::new(),
            ple: Vec::new(),
            token: self.read_tok(),
        })
    }

    fn store_prefix(&mut self, ids: &[u32], n_tokens: usize) {
        match self.prefix.as_ref() {
            None => return,
            Some(cache) if n_tokens < ids.len() && !cache.stores_grid() => return,
            Some(_) => {}
        }
        let capture = match self.capture_prefix(n_tokens) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "prefix capture failed");
                return;
            }
        };
        if let Some(cache) = self.prefix.as_mut() {
            cache.store_capture(ids, &capture);
        }
    }

    /// Snapshot at an exact length, kept in RAM whatever the grid is.
    fn store_prefix_at(&mut self, ids: &[u32], n_tokens: usize) {
        if self.prefix.is_none() || n_tokens == 0 || n_tokens > ids.len() {
            return;
        }
        let capture = match self.capture_prefix(n_tokens) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "prefix capture failed");
                return;
            }
        };
        if let Some(cache) = self.prefix.as_mut() {
            cache.store_warm(ids, &capture);
        }
    }

    /// Layer-major prefill. Projections are one matmul per tensor. The short
    /// convolution and the attention cache still advance one token at a time,
    /// because each step reads the state the previous step wrote.
    fn forward_chunk(
        &mut self,
        start: usize,
        ids: &[u32],
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool, String> {
        if ids.is_empty() || ids.len() > PREFILL_CHUNK {
            return Err(format!(
                "prefill chunk {} outside 1..={PREFILL_CHUNK}",
                ids.len()
            ));
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(false);
        }
        let count = ids.len();
        let c = self.client.clone();
        let h = self.cfg.hidden;
        let bh = self.batch.bh.clone();
        let bn = self.batch.bn.clone();
        let bproj = self.batch.bproj.clone();
        let (emb_fmt, emb_handle, emb_in, emb_out) = {
            let emb = self
                .weights
                .get("token_embd.weight")
                .ok_or("missing tensor token_embd.weight")?;
            (emb.format, emb.handle.clone(), emb.in_dim, emb.out_dim)
        };
        if emb_fmt == QuantFormat::Q6_K {
            let words = emb_fmt.row_bytes(emb_in) * emb_out / 4;
            for t in 0..count {
                Ops::embed_q6k(
                    &c,
                    &self.ids,
                    self.ctx,
                    start + t,
                    &emb_handle,
                    words,
                    &self.hidden,
                    h,
                );
                Ops::copy_f32(&c, &self.hidden, 0, &bh, t * h, h);
            }
        } else {
            for t in 0..ids.len() {
                let id = *ids
                    .get(start + t)
                    .ok_or_else(|| format!("no token at position {}", start + t))?;
                self.embed(id)?;
                Ops::copy_f32(&c, &self.hidden, 0, &bh, t * h, h);
            }
        }

        let n_layer = self.cfg.n_layer;
        for il in 0..n_layer {
            if crate::arch::cancel_requested(cancel) {
                return Ok(false);
            }
            let kind = self.cfg.layers[il];
            self.rms_rows(&bh, &format!("blk.{il}.attn_norm.weight"), &bn, count, h)?;
            match kind {
                Mixer::Conv => self.prefill_conv(il, count)?,
                Mixer::Full | Mixer::Window => self.prefill_attn(il, start, count, kind)?,
            }
            if self.sandwich {
                self.rms_rows(
                    &bproj,
                    &format!("blk.{il}.post_attention_norm.weight"),
                    &bn,
                    count,
                    h,
                )?;
                Ops::copy_f32(&c, &bn, 0, &bproj, 0, count * h);
            }
            Ops::add_inplace(&c, &bh, &bproj, count * h);

            self.rms_rows(&bh, &format!("blk.{il}.ffn_norm.weight"), &bn, count, h)?;
            let bo = self.batch.bo.clone();
            let bo2 = self.batch.bo2.clone();
            let bmid = self.batch.bmid.clone();
            self.project(&format!("blk.{il}.ffn_gate.weight"), &bn, &bo, count)?;
            self.project(&format!("blk.{il}.ffn_up.weight"), &bn, &bo2, count)?;
            Ops::swiglu(&c, &bo, &bo2, &bmid, count * self.cfg.ffn);
            self.project(&format!("blk.{il}.ffn_down.weight"), &bmid, &bproj, count)?;
            if self.sandwich {
                self.rms_rows(
                    &bproj,
                    &format!("blk.{il}.post_ffw_norm.weight"),
                    &bn,
                    count,
                    h,
                )?;
                Ops::copy_f32(&c, &bn, 0, &bproj, 0, count * h);
            }
            Ops::add_inplace(&c, &bh, &bproj, count * h);
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(false);
        }
        Ops::copy_f32(&c, &bh, (count - 1) * h, &self.hidden, 0, h);
        self.rms(&self.hidden, "output_norm.weight", &self.norm, h)?;
        let head = self.head.clone();
        self.linear(&head, &self.norm, &self.logits)?;
        Ops::argmax(
            &c,
            &self.logits,
            &self.argmax_vals,
            &self.argmax_idxs,
            &self.tok_out,
            self.vocab,
            self.chunks,
        );
        Ok(true)
    }

    fn prefill_conv(&mut self, il: usize, count: usize) -> Result<(), String> {
        let c = self.client.clone();
        let h = self.cfg.hidden;
        let bn = self.batch.bn.clone();
        let bcx = self.batch.bcx.clone();
        let bmix = self.batch.bmix.clone();
        let bproj = self.batch.bproj.clone();
        self.project(
            &format!("blk.{il}.shortconv.in_proj.weight"),
            &bn,
            &bcx,
            count,
        )?;
        let state = self
            .conv
            .get(&il)
            .ok_or_else(|| format!("missing conv state for layer {il}"))?
            .clone();
        let conv = self
            .f32w
            .get(&format!("blk.{il}.shortconv.conv.weight"))
            .ok_or_else(|| format!("missing conv kernel for layer {il}"))?
            .clone();
        Ops::short_conv_chunk(&c, &bcx, &state, &conv, &bmix, h, self.cfg.l_cache, count);
        self.project(
            &format!("blk.{il}.shortconv.out_proj.weight"),
            &bmix,
            &bproj,
            count,
        )
    }

    fn prefill_attn(
        &mut self,
        il: usize,
        start: usize,
        count: usize,
        kind: Mixer,
    ) -> Result<(), String> {
        let c = self.client.clone();
        let cfg = self.cfg.clone();
        let bn = self.batch.bn.clone();
        let bq = self.batch.bq.clone();
        let bk = self.batch.bk.clone();
        let bv = self.batch.bv.clone();
        let bgated = self.batch.bgated.clone();
        let blogits = self.batch.blogits.clone();
        let bproj = self.batch.bproj.clone();
        self.project(&format!("blk.{il}.attn_q.weight"), &bn, &bq, count)?;
        self.project(&format!("blk.{il}.attn_k.weight"), &bn, &bk, count)?;
        self.project(&format!("blk.{il}.attn_v.weight"), &bn, &bv, count)?;
        self.project(&format!("blk.{il}.attn_gate.weight"), &bn, &blogits, count)?;

        let qn = self
            .f32w
            .get(&format!("blk.{il}.attn_q_norm.weight"))
            .ok_or_else(|| format!("missing q norm for layer {il}"))?
            .clone();
        let kn = self
            .f32w
            .get(&format!("blk.{il}.attn_k_norm.weight"))
            .ok_or_else(|| format!("missing k norm for layer {il}"))?
            .clone();
        let (freq, theta) = match kind {
            Mixer::Full => (
                self.rope_full
                    .as_ref()
                    .ok_or("missing rope_freqs.weight")?
                    .clone(),
                cfg.rope_base,
            ),
            Mixer::Window => (
                self.rope_swa
                    .as_ref()
                    .ok_or("missing sliding-window rope divisors")?
                    .clone(),
                cfg.rope_base_swa,
            ),
            Mixer::Conv => return Err("conv layer routed to attention".into()),
        };
        let (kcache, vcache) = self
            .kv
            .get(&il)
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?
            .clone();
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        Ops::rms_rope_batch(
            &c,
            &bq,
            &qn,
            &freq,
            count,
            cfg.n_heads,
            cfg.head_dim,
            cfg.rope_dim,
            start,
            theta,
            cfg.eps,
        );
        Ops::rms_rope_batch(
            &c,
            &bk,
            &kn,
            &freq,
            count,
            cfg.n_kv,
            cfg.head_dim,
            cfg.rope_dim,
            start,
            theta,
            cfg.eps,
        );
        let cache_len = self.ctx * cfg.n_kv * cfg.head_dim;
        Ops::kv_store_batch(
            &c,
            &bk,
            &bv,
            &kcache,
            &vcache,
            count,
            cfg.n_kv,
            cfg.head_dim,
            start,
            cache_len,
        );
        self.kv_ops += count as u64;
        if kind == Mixer::Window {
            Ops::window_attn(
                &c,
                &bq,
                &kcache,
                &vcache,
                &bgated,
                count,
                cfg.n_heads,
                cfg.n_kv,
                cfg.head_dim,
                start,
                cfg.window,
                scale,
                cache_len,
            );
        } else {
            Ops::attn_cubek_prefill(
                &c,
                &bq,
                &kcache,
                &vcache,
                &bgated,
                cfg.n_heads,
                cfg.n_kv,
                cfg.head_dim,
                count,
                start + count,
                scale,
                &mut self.attn_scratch,
            )?;
        }
        Ops::head_sigmoid_batch(
            &c,
            &bgated,
            &blogits,
            &bgated,
            count,
            cfg.n_heads,
            cfg.head_dim,
        );
        self.project(
            &format!("blk.{il}.attn_output.weight"),
            &bgated,
            &bproj,
            count,
        )
    }

    fn embed(&self, id: u32) -> Result<(), String> {
        let id = id as usize;
        let start = id * self.emb_row;
        let end = start + self.emb_row;
        if end > self.emb_bytes.len() {
            return Err(format!("token id {id} is outside the embedding table"));
        }
        let row = dequant_row(self.emb_kind, &self.emb_bytes[start..end], self.cfg.hidden)?;
        self.client.write(
            &self.hidden,
            cubecl::bytes::Bytes::from_bytes_vec(f32_bytes(&row)),
        );
        Ok(())
    }

    fn forward(&mut self, id: u32, pos: usize) -> Result<(), String> {
        self.embed(id)?;
        let n_layer = self.cfg.n_layer;
        for il in 0..n_layer {
            self.layer(il, pos)?;
        }
        self.rms(
            &self.hidden,
            "output_norm.weight",
            &self.norm,
            self.cfg.hidden,
        )?;
        let head = self.head.clone();
        self.linear(&head, &self.norm, &self.logits)?;
        Ops::argmax(
            &self.client,
            &self.logits,
            &self.argmax_vals,
            &self.argmax_idxs,
            &self.tok_out,
            self.vocab,
            self.chunks,
        );
        Ok(())
    }

    fn layer(&mut self, il: usize, pos: usize) -> Result<(), String> {
        let kind = self.cfg.layers[il];
        let h = self.cfg.hidden;
        let attn_norm = format!("blk.{il}.attn_norm.weight");
        self.rms(&self.hidden, &attn_norm, &self.norm, h)?;
        match kind {
            Mixer::Conv => self.conv_mix(il)?,
            Mixer::Full | Mixer::Window => self.attn_mix(il, pos, kind)?,
        }
        if self.sandwich {
            let post = format!("blk.{il}.post_attention_norm.weight");
            self.rms(&self.proj, &post, &self.norm, h)?;
            Ops::copy_f32(&self.client, &self.norm, 0, &self.proj, 0, h);
        }
        Ops::add_inplace(&self.client, &self.hidden, &self.proj, h);

        let ffn_norm = format!("blk.{il}.ffn_norm.weight");
        self.rms(&self.hidden, &ffn_norm, &self.norm, h)?;
        self.linear(&format!("blk.{il}.ffn_gate.weight"), &self.norm, &self.gate)?;
        self.linear(&format!("blk.{il}.ffn_up.weight"), &self.norm, &self.up)?;
        Ops::swiglu(&self.client, &self.gate, &self.up, &self.mid, self.cfg.ffn);
        self.linear(&format!("blk.{il}.ffn_down.weight"), &self.mid, &self.proj)?;
        if self.sandwich {
            let post = format!("blk.{il}.post_ffw_norm.weight");
            self.rms(&self.proj, &post, &self.norm, h)?;
            Ops::copy_f32(&self.client, &self.norm, 0, &self.proj, 0, h);
        }
        Ops::add_inplace(&self.client, &self.hidden, &self.proj, h);
        Ok(())
    }

    fn conv_mix(&mut self, il: usize) -> Result<(), String> {
        self.linear(
            &format!("blk.{il}.shortconv.in_proj.weight"),
            &self.norm,
            &self.bcx,
        )?;
        let state = self
            .conv
            .get(&il)
            .ok_or_else(|| format!("missing conv state for layer {il}"))?
            .clone();
        let conv = self
            .f32w
            .get(&format!("blk.{il}.shortconv.conv.weight"))
            .ok_or_else(|| format!("missing conv kernel for layer {il}"))?
            .clone();
        Ops::short_conv(
            &self.client,
            &self.bcx,
            &state,
            &conv,
            &self.mix,
            self.cfg.hidden,
            self.cfg.l_cache,
        );
        self.linear(
            &format!("blk.{il}.shortconv.out_proj.weight"),
            &self.mix,
            &self.proj,
        )
    }

    fn attn_mix(&mut self, il: usize, pos: usize, kind: Mixer) -> Result<(), String> {
        let c = &self.client;
        let cfg = &self.cfg;
        self.linear(&format!("blk.{il}.attn_q.weight"), &self.norm, &self.q)?;
        self.linear(&format!("blk.{il}.attn_k.weight"), &self.norm, &self.k)?;
        self.linear(&format!("blk.{il}.attn_v.weight"), &self.norm, &self.v)?;
        let qn = self
            .f32w
            .get(&format!("blk.{il}.attn_q_norm.weight"))
            .ok_or_else(|| format!("missing q norm for layer {il}"))?
            .clone();
        let kn = self
            .f32w
            .get(&format!("blk.{il}.attn_k_norm.weight"))
            .ok_or_else(|| format!("missing k norm for layer {il}"))?
            .clone();
        Ops::rms_norm_heads(
            c,
            &self.q,
            &qn,
            &self.qn,
            cfg.n_heads,
            cfg.head_dim,
            cfg.head_dim,
            cfg.eps,
        );
        Ops::rms_norm_heads(
            c,
            &self.k,
            &kn,
            &self.kn,
            cfg.n_kv,
            cfg.head_dim,
            cfg.head_dim,
            cfg.eps,
        );
        let (freq, theta) = match kind {
            Mixer::Full => (
                self.rope_full
                    .as_ref()
                    .ok_or("missing rope_freqs.weight")?
                    .clone(),
                cfg.rope_base,
            ),
            Mixer::Window => (
                self.rope_swa
                    .as_ref()
                    .ok_or("missing sliding-window rope divisors")?
                    .clone(),
                cfg.rope_base_swa,
            ),
            Mixer::Conv => return Err("conv layer routed to attention".into()),
        };
        Ops::rope_norm(
            c,
            &self.qn,
            &freq,
            cfg.n_heads,
            cfg.head_dim,
            cfg.rope_dim,
            pos,
            theta,
        );
        Ops::rope_norm(
            c,
            &self.kn,
            &freq,
            cfg.n_kv,
            cfg.head_dim,
            cfg.rope_dim,
            pos,
            theta,
        );
        let (kcache, vcache) = self
            .kv
            .get(&il)
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?
            .clone();
        Ops::kv_store(
            c,
            &self.kn,
            &self.v,
            &kcache,
            &vcache,
            pos,
            cfg.n_kv,
            cfg.head_dim,
            self.ctx,
        );
        self.kv_ops += 1;
        let n = pos + 1;
        let t0 = if kind == Mixer::Window {
            n.saturating_sub(cfg.window)
        } else {
            0
        };
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        Ops::attn_scores(
            c,
            &self.qn,
            &kcache,
            &self.scores,
            cfg.n_heads,
            cfg.n_kv,
            cfg.head_dim,
            n,
            self.ctx,
            scale,
            t0,
        );
        Ops::attn_softmax(c, &self.scores, cfg.n_heads, n, self.ctx, t0);
        Ops::attn_output(
            c,
            &self.scores,
            &vcache,
            &self.attn,
            cfg.n_heads,
            cfg.n_kv,
            cfg.head_dim,
            n,
            self.ctx,
            t0,
        );
        self.linear(
            &format!("blk.{il}.attn_gate.weight"),
            &self.norm,
            &self.gate_logits,
        )?;
        Ops::head_sigmoid(
            c,
            &self.attn,
            &self.gate_logits,
            &self.gated,
            cfg.n_heads,
            cfg.head_dim,
        );
        self.linear(
            &format!("blk.{il}.attn_output.weight"),
            &self.gated,
            &self.proj,
        )
    }

    fn pick_token(
        &mut self,
        sampler: &mut crate::Sampler,
        generated: &[crate::Token],
        options: &crate::GenerateOptions,
    ) -> Result<u32, String> {
        if let Some(tok) =
            crate::sample::reasoning_force(generated, options.reasoning_budget, options.think_end)
        {
            return Ok(tok);
        }
        if sampler.is_greedy() {
            return Ok(self.read_tok());
        }
        // `stepped` is the context already accepted, prompt included.
        let history = self.stepped.tokens().to_vec();
        let bytes: Vec<u8> = self
            .client
            .read_one(self.logits.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        let need = self.vocab * 4;
        if bytes.len() < need {
            return Err(format!("logits have {} bytes, need {need}", bytes.len()));
        }
        let mut logits: Vec<f32> = bytes[..need]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(sampler.sample(&mut logits, &history, self.eos_id))
    }

    fn read_tok(&self) -> u32 {
        let bytes: Vec<u8> = self
            .client
            .read_one(self.tok_out.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        if bytes.len() >= 4 {
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        }
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String> {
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
    ) -> Result<GenReport, String> {
        let max_tokens = options.max_tokens;
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if max_tokens == 0 {
            return Err("max_tokens must be at least 1".into());
        }
        if prompt_ids.len() + max_tokens > self.ctx {
            return Err(format!(
                "prompt {} + max_tokens {max_tokens} exceeds context {}",
                prompt_ids.len(),
                self.ctx
            ));
        }
        if options.is_cancelled() {
            return Ok(GenReport::cancelled(prompt_ids.len()));
        }
        self.set_ids(prompt_ids);
        let prompt_len = prompt_ids.len();
        let mut sampler = crate::Sampler::new(options.sample.clone());
        let first_forced =
            crate::sample::reasoning_force(&[], options.reasoning_budget, options.think_end)
                .is_some();
        // A chat turn re-sends the conversation, so the new prompt usually
        // extends what is still resident and only the new message is stepped.
        let mut resume = self.stepped.continue_len(prompt_ids);
        if resume == 0 {
            self.reset_state();
            resume = self.restore_prefix(prompt_ids).unwrap_or(0);
        }
        if !sampler.is_greedy() && !first_forced && resume == prompt_len {
            self.reset_state();
            resume = 0;
        }
        let prefill_start = Instant::now();
        let mut progress = crate::progress::Progress::prefill(quiet, prompt_len);
        let mut prefilled = resume;
        let mut chunk_idx = 0usize;
        let mut prefill_cancelled = false;
        while prefilled < prompt_len {
            if options.is_cancelled() {
                prefill_cancelled = true;
                break;
            }
            let count = PREFILL_CHUNK.min(prompt_len - prefilled);
            let t0 = Instant::now();
            let completed = self.forward_chunk(
                prefilled,
                &prompt_ids[prefilled..prefilled + count],
                options.cancel.as_deref(),
            )?;
            if !completed {
                prefill_cancelled = true;
                break;
            }
            self.stepped
                .record(&prompt_ids[prefilled..prefilled + count]);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            prefilled += count;
            progress.step(prefilled);
            if prefilled == prompt_len || crate::prefix::should_store(prefilled, prompt_len) {
                self.store_prefix(prompt_ids, prefilled);
                let boundary = options.cache_boundary;
                if prefilled == prompt_len && boundary > 0 && boundary < prompt_len {
                    self.store_prefix_at(prompt_ids, boundary);
                }
            }
            chunk_idx += 1;
        }
        // A full cache hit leaves no chunk to capture; re-store the end so the
        // warm entry survives more than one use.
        if !prefill_cancelled && resume == prompt_len && prompt_len > 0 {
            self.store_prefix(prompt_ids, prompt_len);
            let boundary = options.cache_boundary;
            if boundary > 0 && boundary < prompt_len {
                self.store_prefix_at(prompt_ids, boundary);
            }
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        if !prefill_cancelled {
            progress.prefill_done(prefilled);
        }
        let mut vram_peak_mb = crate::arch::qwen35::vram_used_mb();
        let mut generated: Vec<Token> = Vec::with_capacity(max_tokens);
        let mut last = 0u32;
        let mut stop = StopReason::MaxTokens;
        if prefill_cancelled || options.is_cancelled() {
            stop = StopReason::Cancelled;
        } else {
            last = self.pick_token(&mut sampler, &generated, options)?;
            generated.push(Token::plain(last));
            if options.is_cancelled() || !on_token(last) {
                stop = StopReason::Cancelled;
            } else if last == self.eos_id {
                stop = StopReason::Eos;
            }
        }
        let mut decode_total_ms = 0.0f64;
        let mut steps_timed = 0usize;
        let mut decode_progress = crate::progress::Progress::decode(quiet, max_tokens);
        for step in 0..max_tokens.saturating_sub(1) {
            if stop == StopReason::Eos || stop == StopReason::Cancelled {
                break;
            }
            if options.is_cancelled() {
                stop = StopReason::Cancelled;
                break;
            }
            let t0 = Instant::now();
            self.stepped.record(&[last]);
            self.forward(last, self.stepped.len() - 1)?;
            if options.is_cancelled() {
                stop = StopReason::Cancelled;
                break;
            }
            last = self.pick_token(&mut sampler, &generated, options)?;
            if options.is_cancelled() {
                stop = StopReason::Cancelled;
                break;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            decode_total_ms += ms;
            steps_timed += 1;
            vram_peak_mb = vram_peak_mb.max(crate::arch::qwen35::vram_used_mb());
            generated.push(Token::plain(last));
            decode_progress.step(generated.len());
            if last == self.eos_id {
                stop = StopReason::Eos;
                break;
            }
            if !on_token(last) {
                stop = StopReason::Cancelled;
                break;
            }
        }
        if stop == StopReason::Cancelled {
            hoshino_kernels::backend::sync();
        }
        decode_progress.decode_done(generated.len());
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
        let computed = if prefill_cancelled {
            prefilled.saturating_sub(resume)
        } else {
            prompt_len.saturating_sub(resume)
        };
        let prefill_tok_s = if prefill_ms > 0.0 && computed > 0 {
            computed as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenReport {
            tokens: generated,
            prefill_ms,
            prefill_tok_s,
            decode_ms_per_tok,
            decode_tok_s,
            counters: crate::Counters {
                kv_ops: self.kv_ops,
                ..Default::default()
            },
            prefix_cached: resume,
            vram_peak_mb,
            stop_reason: stop,
            ..GenReport::new(prompt_len)
        })
    }
}

fn check_f32_shape(
    cfg: &LfmConfig,
    name: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    let expect = if name == "rope_freqs.weight" {
        (cfg.rope_dim / 2, 1)
    } else if name.ends_with("shortconv.conv.weight") {
        (cfg.l_cache, cfg.hidden)
    } else if name.ends_with("attn_q_norm.weight") || name.ends_with("attn_k_norm.weight") {
        (cfg.head_dim, 1)
    } else {
        (cfg.hidden, 1)
    };
    if (in_dim, out_dim) != expect {
        return Err(format!(
            "{name} is {out_dim}x{in_dim}, expected {}x{}",
            expect.1, expect.0
        ));
    }
    Ok(())
}

fn require_tensors(
    cfg: &LfmConfig,
    weights: &std::collections::HashMap<String, Weight>,
    f32w: &std::collections::HashMap<String, Handle>,
    sandwich: bool,
) -> Result<(), String> {
    let need_f32 = |name: &str| {
        if f32w.contains_key(name) {
            Ok(())
        } else {
            Err(format!("missing tensor {name}"))
        }
    };
    let need_w = |name: &str, out_dim: usize, in_dim: usize| -> Result<(), String> {
        let w = weights
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if w.out_dim != out_dim || w.in_dim != in_dim {
            return Err(format!(
                "{name} is {}x{}, expected {out_dim}x{in_dim}",
                w.out_dim, w.in_dim
            ));
        }
        Ok(())
    };
    need_f32("output_norm.weight")?;
    let q_out = cfg.n_heads * cfg.head_dim;
    let kv_out = cfg.n_kv * cfg.head_dim;
    for (il, kind) in cfg.layers.iter().enumerate() {
        need_f32(&format!("blk.{il}.attn_norm.weight"))?;
        need_f32(&format!("blk.{il}.ffn_norm.weight"))?;
        if sandwich {
            need_f32(&format!("blk.{il}.post_attention_norm.weight"))?;
            need_f32(&format!("blk.{il}.post_ffw_norm.weight"))?;
        }
        need_w(&format!("blk.{il}.ffn_gate.weight"), cfg.ffn, cfg.hidden)?;
        need_w(&format!("blk.{il}.ffn_up.weight"), cfg.ffn, cfg.hidden)?;
        need_w(&format!("blk.{il}.ffn_down.weight"), cfg.hidden, cfg.ffn)?;
        match kind {
            Mixer::Conv => {
                need_f32(&format!("blk.{il}.shortconv.conv.weight"))?;
                need_w(
                    &format!("blk.{il}.shortconv.in_proj.weight"),
                    3 * cfg.hidden,
                    cfg.hidden,
                )?;
                need_w(
                    &format!("blk.{il}.shortconv.out_proj.weight"),
                    cfg.hidden,
                    cfg.hidden,
                )?;
            }
            Mixer::Full | Mixer::Window => {
                need_w(&format!("blk.{il}.attn_q.weight"), q_out, cfg.hidden)?;
                need_w(&format!("blk.{il}.attn_k.weight"), kv_out, cfg.hidden)?;
                need_w(&format!("blk.{il}.attn_v.weight"), kv_out, cfg.hidden)?;
                need_w(&format!("blk.{il}.attn_output.weight"), cfg.hidden, q_out)?;
                need_w(
                    &format!("blk.{il}.attn_gate.weight"),
                    cfg.n_heads,
                    cfg.hidden,
                )?;
                need_f32(&format!("blk.{il}.attn_q_norm.weight"))?;
                need_f32(&format!("blk.{il}.attn_k_norm.weight"))?;
            }
        }
    }
    Ok(())
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|f| *f >= 0.0 && f.fract() == 0.0)
            .map(|f| f as u64)
    })
}

fn as_f32(v: &Value) -> Option<f32> {
    v.as_f64()
        .map(|f| f as f32)
        .or_else(|| v.as_u64().map(|n| n as f32))
}

fn meta_u64(meta: &BTreeMap<String, Value>, key: &str) -> Result<u64, String> {
    meta.get(key)
        .and_then(as_u64)
        .ok_or_else(|| format!("GGUF is missing {key}"))
}

fn meta_f32(meta: &BTreeMap<String, Value>, key: &str) -> Result<f32, String> {
    meta.get(key)
        .and_then(as_f32)
        .ok_or_else(|| format!("GGUF is missing {key}"))
}

fn meta_bool(v: &Value) -> Option<bool> {
    v.as_bool().or_else(|| as_u64(v).map(|n| n != 0))
}

fn parse_lfm3(meta: &BTreeMap<String, Value>) -> Result<LfmConfig, String> {
    let family = metadata_str(meta, "general.architecture").unwrap_or("");
    if family != "lfm3" {
        return Err(format!(
            "unsupported model architecture '{family}', expected lfm3"
        ));
    }
    let k = |name: &str| format!("lfm3.{name}");
    if let Some(v) = meta.get(&k("attention.causal")) {
        if meta_bool(v) == Some(false) {
            return Err(
                "non-causal lfm3 attention is not implemented; the GGUF must be causal".into(),
            );
        }
    }
    let n_layer = meta_u64(meta, &k("block_count"))? as usize;
    let hidden = meta_u64(meta, &k("embedding_length"))? as usize;
    let ffn = meta_u64(meta, &k("feed_forward_length"))? as usize;
    let n_heads = meta_u64(meta, &k("attention.head_count"))? as usize;
    if n_layer == 0 || hidden == 0 || ffn == 0 || n_heads == 0 {
        return Err("lfm3 metadata has a zero dimension".into());
    }
    if !hidden.is_multiple_of(n_heads) {
        return Err(format!(
            "embedding_length {hidden} is not divisible by head_count {n_heads}"
        ));
    }
    let head_dim = match meta.get(&k("attention.key_length")).and_then(as_u64) {
        Some(v) => v as usize,
        None => hidden / n_heads,
    };
    if let Some(v) = meta.get(&k("attention.value_length")).and_then(as_u64) {
        if v as usize != head_dim {
            return Err(format!(
                "value_length {v} != key_length {head_dim}; only equal head widths are supported"
            ));
        }
    }
    let rope_dim = match meta.get(&k("rope.dimension_count")).and_then(as_u64) {
        Some(v) => v as usize,
        None => head_dim,
    };
    if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
        return Err(format!(
            "rope.dimension_count {rope_dim} must be even and no wider than the head ({head_dim})"
        ));
    }
    let kv = meta_u64_list(meta, &k("attention.head_count_kv"), n_layer)?;
    let swa = meta_bool_list(meta, &k("attention.sliding_window_pattern"), n_layer)?;
    let mut n_kv = 0usize;
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        if kv[i] == 0 {
            layers.push(Mixer::Conv);
            continue;
        }
        if n_kv == 0 {
            n_kv = kv[i] as usize;
        } else if kv[i] as usize != n_kv {
            return Err(format!(
                "layer {i} has {} kv heads, layer 0's attention group has {n_kv}",
                kv[i]
            ));
        }
        layers.push(if swa[i] { Mixer::Window } else { Mixer::Full });
    }
    if n_kv != 0 && !n_heads.is_multiple_of(n_kv) {
        return Err(format!(
            "head_count {n_heads} is not divisible by head_count_kv {n_kv}"
        ));
    }
    let l_cache = meta_u64(meta, &k("shortconv.l_cache"))? as usize;
    if l_cache < 2 {
        return Err(format!(
            "shortconv.l_cache {l_cache} needs a previous token to shift"
        ));
    }
    let window = meta_u64(meta, &k("attention.sliding_window"))? as usize;
    if window == 0 {
        return Err("attention.sliding_window must be at least 1".into());
    }
    Ok(LfmConfig {
        n_layer,
        hidden,
        ffn,
        n_heads,
        n_kv,
        head_dim,
        rope_dim,
        rope_base: meta_f32(meta, &k("rope.freq_base"))?,
        rope_base_swa: meta_f32(meta, &k("rope.freq_base_swa"))?,
        eps: meta_f32(meta, &k("attention.layer_norm_rms_epsilon"))?,
        window,
        l_cache,
        layers,
    })
}

fn meta_u64_list(meta: &BTreeMap<String, Value>, key: &str, n: usize) -> Result<Vec<u64>, String> {
    let v = meta
        .get(key)
        .ok_or_else(|| format!("GGUF is missing {key}"))?;
    if let Some(one) = as_u64(v) {
        return Ok(vec![one; n]);
    }
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{key} is not an array"))?;
    if arr.len() != n {
        return Err(format!("{key} has {} entries, expected {n}", arr.len()));
    }
    arr.iter()
        .map(|v| as_u64(v).ok_or_else(|| format!("{key} has a non-integer entry")))
        .collect()
}

fn meta_bool_list(
    meta: &BTreeMap<String, Value>,
    key: &str,
    n: usize,
) -> Result<Vec<bool>, String> {
    let v = meta
        .get(key)
        .ok_or_else(|| format!("GGUF is missing {key}"))?;
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{key} is not an array"))?;
    if arr.len() != n {
        return Err(format!("{key} has {} entries, expected {n}", arr.len()));
    }
    arr.iter()
        .map(|v| meta_bool(v).ok_or_else(|| format!("{key} has a non-bool entry")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta_1_7b() -> BTreeMap<String, Value> {
        // The published 1.7B pattern: two convolutions, one full layer, then
        // five (conv, window, conv, full) groups, then a trailing convolution.
        let kinds = [
            "conv", "conv", "full", "conv", "swa", "conv", "full", "conv", "swa", "conv", "full",
            "conv", "swa", "conv", "full", "conv", "swa", "conv", "full", "conv", "swa", "conv",
            "full", "conv",
        ];
        let kv: Vec<u32> = kinds
            .iter()
            .map(|k| if *k == "conv" { 0 } else { 4 })
            .collect();
        let swa: Vec<bool> = kinds.iter().map(|k| *k == "swa").collect();
        let mut m = BTreeMap::new();
        m.insert("general.architecture".into(), json!("lfm3"));
        m.insert("lfm3.block_count".into(), json!(24));
        m.insert("lfm3.embedding_length".into(), json!(2048));
        m.insert("lfm3.feed_forward_length".into(), json!(7680));
        m.insert("lfm3.attention.head_count".into(), json!(16));
        m.insert("lfm3.attention.head_count_kv".into(), json!(kv));
        m.insert("lfm3.attention.key_length".into(), json!(128));
        m.insert("lfm3.attention.value_length".into(), json!(128));
        m.insert("lfm3.rope.dimension_count".into(), json!(128));
        m.insert("lfm3.rope.freq_base".into(), json!(1.0e6));
        m.insert("lfm3.rope.freq_base_swa".into(), json!(1.0e4));
        m.insert(
            "lfm3.attention.layer_norm_rms_epsilon".into(),
            json!(1.0e-5),
        );
        m.insert("lfm3.attention.sliding_window".into(), json!(256));
        m.insert("lfm3.attention.sliding_window_pattern".into(), json!(swa));
        m.insert("lfm3.shortconv.l_cache".into(), json!(7));
        m
    }

    #[test]
    fn lfm3_1_7b_metadata_splits_conv_full_and_window() {
        let cfg = parse_lfm3(&meta_1_7b()).expect("parse");
        assert_eq!(cfg.n_layer, 24);
        assert_eq!(cfg.hidden, 2048);
        assert_eq!(cfg.ffn, 7680);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv, 4);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.l_cache, 7);
        assert_eq!(cfg.window, 256);
        assert_eq!(cfg.layers.iter().filter(|m| **m == Mixer::Conv).count(), 13);
        assert_eq!(cfg.layers.iter().filter(|m| **m == Mixer::Full).count(), 6);
        assert_eq!(
            cfg.layers.iter().filter(|m| **m == Mixer::Window).count(),
            5
        );
        assert_eq!(cfg.layers[0], Mixer::Conv);
        assert_eq!(cfg.layers[2], Mixer::Full);
        assert_eq!(cfg.layers[4], Mixer::Window);
        assert_eq!(cfg.layers[23], Mixer::Conv);
    }

    #[test]
    fn non_causal_lfm3_is_refused() {
        let mut meta = meta_1_7b();
        meta.insert("lfm3.attention.causal".into(), json!(false));
        let err = parse_lfm3(&meta).unwrap_err();
        assert!(err.contains("causal"), "{err}");
    }

    #[test]
    fn lfm2_is_not_this_arch() {
        let mut meta = meta_1_7b();
        meta.insert("general.architecture".into(), json!("lfm2"));
        let err = parse_lfm3(&meta).unwrap_err();
        assert!(err.contains("lfm3"), "{err}");
    }
}
