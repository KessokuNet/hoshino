use super::hadamard::Hadamard;
use crate::ModelArch;
use cubecl::prelude::*;
use cubecl_common::bytes::Bytes;
use cubecl_runtime::client::Client;
use cubecl_runtime::runtime::Runtime as _;
use cubecl_runtime::server::Handle;
use hoshino_gguf::loader::{GgufFile, metadata_u64};
use hoshino_kernels::attention::DecodeScratch;
use hoshino_kernels::ops::Ops;
use hoshino_kernels::quant;
use hoshino_num::QuantFormat;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub const HIDDEN: usize = 2560;
pub const N_LAYER: usize = 32;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const FFN: usize = 9216;
pub const VOCAB: usize = 248320;
pub const ROPE_DIM: usize = 64;
pub const ROPE_BASE: f32 = 10_000_000.0;
pub const EPS: f32 = 1e-6;
pub const N_K_HEADS: usize = 16;
pub const N_V_HEADS: usize = 32;
pub const GDN_DIM: usize = 128;
pub const KEY_DIM: usize = N_K_HEADS * GDN_DIM;
pub const VALUE_DIM: usize = N_V_HEADS * GDN_DIM;
pub const CONV_CHANNELS: usize = 2 * KEY_DIM + VALUE_DIM;
pub const FULL_ATTN_INTERVAL: usize = 4;
/// Prompt tokens scored by one prefill matmul. Decode stays one-token GEMV.
const PREFILL_CHUNK: usize = 256;
/// The Q2 tile pays for a split-K partial and a Q8 round trip. Below this
/// many tokens the token-tile matmul is faster (5 tokens: 686 ms vs 574 ms
/// on Bonsai-2-9B) and already matches decode.
const Q2_TILE_MIN: usize = 32;
/// Cache length at which the cubek decode launch beats the handrolled
/// scores/softmax/output trio. Measured on Qwen3.5-4B geometry at 64-lane
/// planes: the trio wins below 128 positions, cubek wins from 128 up and at
/// 8192 it takes 1.9 ms against 17.7 ms.
const CUBEK_DECODE_MIN: usize = 128;
const ARGMAX_CHUNKS: usize = 256;

type Rt = cubecl::wgpu::WgpuRuntime<cubecl::wgpu::AutoCompiler>;

pub fn test_client() -> Client {
    Rt::client(&cubecl::wgpu::WgpuDevice::default())
}

#[derive(Clone)]
pub struct Weight {
    pub handle: Handle,
    pub format: QuantFormat,
    pub in_dim: usize,
    pub out_dim: usize,
    pub bytes: usize,
}

pub struct Qwen35Arch {
    inf: Option<Inference>,
    eos_id: u32,
}

impl Qwen35Arch {
    pub fn new(gguf: &GgufFile, eos_id: u32) -> Self {
        Self { inf: None, eos_id }
    }

    pub fn setup(&mut self, gguf: &GgufFile, ctx: usize) -> Result<(), String> {
        let path = gguf.path.clone();
        let inf = Inference::load(&path, gguf, ctx, self.eos_id)?;
        self.inf = Some(inf);
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate(prompt_ids, max_tokens, quiet)
    }

    /// Generation, calling `on_token` for every emitted token. Returning
    /// `false` stops generation at the next token boundary (client disconnect
    /// or deadline); the report's `stop_reason` then says `Cancelled`.
    pub fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate_stream(prompt_ids, options, quiet, on_token)
    }

    pub fn decode_text(&self, ids: &[u32], tok: &hoshino_text::PromptTokenizer) -> String {
        let _ = self;
        String::new()
    }
}

impl ModelArch for Qwen35Arch {
    fn name(&self) -> &'static str {
        "qwen35"
    }

    fn n_layers(&self) -> usize {
        N_LAYER
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String> {
        Qwen35Arch::generate(self, prompt_ids, max_tokens, quiet)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate_stream(prompt_ids, options, quiet, on_token)
    }
}

pub struct Inference {
    client: Client,
    pub ctx: usize,
    pub eos_id: u32,
    weights: HashMap<String, Weight>,
    ids: Handle,
    tok_out: Handle,
    // activations, allocated once
    hidden: Handle,
    norm: Handle,
    proj_out: Handle,
    gate: Handle,
    up: Handle,
    mid: Handle,
    ffn_out: Handle,
    // attention
    qfull: Handle,
    qnorm: Handle,
    kraw: Handle,
    knorm: Handle,
    vattn: Handle,
    attn_raw: Handle,
    attn_gated: Handle,
    scores: Handle,
    // normed queries and cubek's prefill output, token-major
    bqnorm: Handle,
    battn: Handle,
    attn_scratch: DecodeScratch,
    // prefill scratch, token-major, one slot per PREFILL_CHUNK token
    bh: Handle,
    bn: Handle,
    bq: Handle,
    bqs: Handle,
    /// Q8-rounded activations for the Q2/PQ2 prefill tile, which dots f32.
    bqact: Handle,
    bproj: Handle,
    bqkv: Handle,
    bz: Handle,
    bk: Handle,
    bv: Handle,
    bbeta: Handle,
    balpha: Handle,
    bo: Handle,
    bo2: Handle,
    bmid: Handle,
    // gated delta net
    qkv: Handle,
    z: Handle,
    beta_in: Handle,
    alpha_in: Handle,
    beta: Handle,
    decay: Handle,
    conv_q: Handle,
    conv_k: Handle,
    conv_v: Handle,
    gdn_q: Handle,
    gdn_k: Handle,
    gdn_y: Handle,
    gdn_inv: Handle,
    gdn_norm: Handle,
    // quantized activation (Q8 values + per-32-block scales); every matvec
    // reads the activation through these two buffers
    qact: Handle,
    qact_scale: Handle,
    // output
    logits: Handle,
    argmax_vals: Handle,
    argmax_idxs: Handle,
    // per layer state
    kv_cache: HashMap<usize, (Handle, Handle)>,
    gdn_state: HashMap<usize, Handle>,
    conv_ring: HashMap<usize, Handle>,
    pub kv_ops: u64,
    pub sampler_calls: u64,
    n_embd: usize,
    n_ff: usize,
    n_vocab: usize,
    output_name: String,
    hadamard: Option<Hadamard>,
    prefix: Option<crate::prefix::Cache>,
}

fn alloc_f32(client: &Client, n: usize) -> Handle {
    client.empty(n * size_of::<f32>())
}

fn same(gguf: &GgufFile, key: &str, want: usize) -> Result<(), String> {
    if let Some(v) = metadata_u64(&gguf.metadata, key) {
        if v as usize != want {
            return Err(format!("{key} is {v}, this build runs {want}"));
        }
    }
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn vram_used_mb() -> f64 {
    for card in ["card1", "card0"] {
        let path = format!("/sys/class/drm/{card}/device/mem_info_vram_used");
        if let Ok(s) = std::fs::read_to_string(path) {
            if let Ok(v) = s.trim().parse::<u64>() {
                return v as f64 / (1024.0 * 1024.0);
            }
        }
    }
    0.0
}

impl Inference {
    pub fn load(path: &Path, gguf: &GgufFile, ctx: usize, eos_id: u32) -> Result<Self, String> {
        let n_embd = metadata_u64(&gguf.metadata, "qwen35.embedding_length")
            .map(|v| v as usize)
            .unwrap_or(HIDDEN);
        let n_ff = metadata_u64(&gguf.metadata, "qwen35.feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(FFN);
        same(gguf, "qwen35.block_count", N_LAYER)?;
        same(gguf, "qwen35.attention.head_count", N_HEADS)?;
        same(gguf, "qwen35.attention.head_count_kv", N_KV)?;
        same(gguf, "qwen35.attention.key_length", HEAD_DIM)?;
        same(gguf, "qwen35.attention.value_length", HEAD_DIM)?;
        same(gguf, "qwen35.full_attention_interval", FULL_ATTN_INTERVAL)?;
        same(gguf, "qwen35.ssm.group_count", N_K_HEADS)?;
        same(gguf, "qwen35.ssm.state_size", GDN_DIM)?;
        same(gguf, "qwen35.ssm.inner_size", VALUE_DIM)?;
        same(gguf, "qwen35.rope.dimension_count", ROPE_DIM)?;
        if n_ff < CONV_CHANNELS || n_ff % 32 != 0 || n_embd % 32 != 0 {
            return Err(format!(
                "qwen35 shape embd={n_embd} ffn={n_ff} is not a multiple of 32, or ffn is narrower than the conv"
            ));
        }
        let client = Rt::client(&cubecl::wgpu::WgpuDevice::default());
        let file =
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("mmap {}: {e}", path.display()))?;

        let mut weights = HashMap::new();
        for t in &gguf.tensors {
            let start = (gguf.data_offset + t.offset) as usize;
            let end = start + t.size as usize;
            if end > map.len() {
                return Err(format!("tensor {} extends past file end", t.name));
            }
            let in_dim = t.shape[0] as usize;
            let out_dim = if t.shape.len() > 1 {
                t.shape[1] as usize
            } else {
                1
            };
            // One spare word past the tensor end: the Q6_K/Q8_0/Q4_0 block
            // loaders read across word boundaries (`hoshino_num::cube::word_at`).
            let mut padded = map[start..end].to_vec();
            padded.extend_from_slice(&[0u8; 4]);
            let handle = client.create_from_slice(&padded);
            drop(padded);
            weights.insert(
                t.name.clone(),
                Weight {
                    handle,
                    format: QuantFormat::from_kind(t.kind).ok_or_else(|| {
                        format!("tensor {} has unsupported kind {}", t.name, t.kind)
                    })?,
                    in_dim,
                    out_dim,
                    bytes: t.size as usize,
                },
            );
        }
        drop(map);

        let ids = client.create_from_slice(&vec![0u8; ctx * 4]);
        let tok_out = client.create_from_slice(&[0u8; 4]);

        let mut kv_cache = HashMap::new();
        let mut state = HashMap::new();
        let mut ring = HashMap::new();
        for il in 0..N_LAYER {
            if (il + 1) % FULL_ATTN_INTERVAL == 0 {
                let k = alloc_f32(&client, ctx * N_KV * HEAD_DIM);
                let v = alloc_f32(&client, ctx * N_KV * HEAD_DIM);
                Ops::zero(&client, &k, ctx * N_KV * HEAD_DIM);
                Ops::zero(&client, &v, ctx * N_KV * HEAD_DIM);
                kv_cache.insert(il, (k, v));
            } else {
                let s = alloc_f32(&client, N_V_HEADS * GDN_DIM * GDN_DIM);
                let r = alloc_f32(&client, 4 * CONV_CHANNELS);
                Ops::zero(&client, &s, N_V_HEADS * GDN_DIM * GDN_DIM);
                Ops::zero(&client, &r, 4 * CONV_CHANNELS);
                state.insert(il, s);
                ring.insert(il, r);
            }
        }

        let c = &client;
        let output_name = if weights.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let n_vocab = weights.get(output_name).map(|w| w.out_dim).unwrap_or(VOCAB);
        let hadamard =
            Hadamard::from_gguf(gguf, &client, N_LAYER, (VALUE_DIM, N_V_HEADS, N_K_HEADS))?;
        let hadamard_v = metadata_u64(&gguf.metadata, "prism.hadamard.version").unwrap_or(0);
        let arch = format!(
            "qwen35 embd={n_embd} ff={n_ff} vocab={n_vocab} layers={N_LAYER} heads={N_HEADS} kv={N_KV} hd={HEAD_DIM} kh={N_K_HEADS} vh={N_V_HEADS} gdn={GDN_DIM} conv={CONV_CHANNELS} full={FULL_ATTN_INTERVAL} hadamard={hadamard_v}"
        );
        let prefix = crate::prefix::Cache::from_env(path, gguf, &arch);
        let inf = Self {
            client: client.clone(),
            ctx,
            eos_id,
            weights,
            ids,
            tok_out,
            hidden: alloc_f32(c, n_embd),
            norm: alloc_f32(c, n_embd),
            proj_out: alloc_f32(c, n_embd),
            gate: alloc_f32(c, n_ff),
            up: alloc_f32(c, n_ff),
            mid: alloc_f32(c, n_ff),
            ffn_out: alloc_f32(c, n_embd),
            qfull: alloc_f32(c, N_HEADS * HEAD_DIM * 2),
            qnorm: alloc_f32(c, N_HEADS * HEAD_DIM),
            kraw: alloc_f32(c, N_KV * HEAD_DIM),
            knorm: alloc_f32(c, N_KV * HEAD_DIM),
            vattn: alloc_f32(c, N_KV * HEAD_DIM),
            attn_raw: alloc_f32(c, N_HEADS * HEAD_DIM),
            attn_gated: alloc_f32(c, N_HEADS * HEAD_DIM),
            scores: alloc_f32(c, N_HEADS * ctx),
            bqnorm: alloc_f32(c, PREFILL_CHUNK * N_HEADS * HEAD_DIM),
            battn: alloc_f32(c, PREFILL_CHUNK * N_HEADS * HEAD_DIM),
            attn_scratch: DecodeScratch::new(),
            bh: alloc_f32(c, PREFILL_CHUNK * n_embd),
            bn: alloc_f32(c, PREFILL_CHUNK * n_embd),
            bq: alloc_f32(c, PREFILL_CHUNK * n_ff),
            bqs: alloc_f32(c, PREFILL_CHUNK * (n_ff / 32)),
            bqact: alloc_f32(c, PREFILL_CHUNK * n_ff),
            bproj: alloc_f32(c, PREFILL_CHUNK * n_embd),
            bqkv: alloc_f32(c, PREFILL_CHUNK * CONV_CHANNELS),
            bz: alloc_f32(c, PREFILL_CHUNK * VALUE_DIM),
            bk: alloc_f32(c, PREFILL_CHUNK * N_KV * HEAD_DIM),
            bv: alloc_f32(c, PREFILL_CHUNK * N_KV * HEAD_DIM),
            bbeta: alloc_f32(c, PREFILL_CHUNK * N_V_HEADS),
            balpha: alloc_f32(c, PREFILL_CHUNK * N_V_HEADS),
            bo: alloc_f32(c, PREFILL_CHUNK * n_ff),
            bo2: alloc_f32(c, PREFILL_CHUNK * n_ff),
            bmid: alloc_f32(c, PREFILL_CHUNK * n_ff),
            qkv: alloc_f32(c, CONV_CHANNELS),
            z: alloc_f32(c, VALUE_DIM),
            beta_in: alloc_f32(c, N_V_HEADS),
            alpha_in: alloc_f32(c, N_V_HEADS),
            beta: alloc_f32(c, N_V_HEADS),
            decay: alloc_f32(c, N_V_HEADS),
            conv_q: alloc_f32(c, KEY_DIM),
            conv_k: alloc_f32(c, KEY_DIM),
            conv_v: alloc_f32(c, VALUE_DIM),
            gdn_q: alloc_f32(c, KEY_DIM),
            gdn_k: alloc_f32(c, KEY_DIM),
            gdn_y: alloc_f32(c, VALUE_DIM),
            gdn_inv: alloc_f32(c, N_V_HEADS),
            gdn_norm: alloc_f32(c, VALUE_DIM),
            qact: alloc_f32(c, n_ff),
            qact_scale: alloc_f32(c, n_ff / 32),
            logits: alloc_f32(c, n_vocab),
            argmax_vals: alloc_f32(c, ARGMAX_CHUNKS),
            argmax_idxs: alloc_f32(c, ARGMAX_CHUNKS),
            kv_cache,
            gdn_state: state,
            conv_ring: ring,
            kv_ops: 0,
            sampler_calls: 0,
            n_embd,
            n_ff,
            n_vocab,
            output_name: output_name.to_string(),
            hadamard,
            prefix,
        };
        Ok(inf)
    }

    fn wants_fold(&self, name: &str) -> bool {
        self.hadamard
            .as_ref()
            .is_some_and(|h| h.folded.contains(name))
    }

    /// Forward Hadamard of `rows` contiguous vectors of `width`, in place.
    fn fold_rows(&self, buf: &Handle, rows: usize, width: usize) -> Result<(), String> {
        let Some(h) = &self.hadamard else {
            return Ok(());
        };
        let signs = h.signs(width)?;
        Ops::hadamard(
            &self.client,
            buf,
            signs,
            rows,
            width,
            h.block,
            h.signs_after,
        );
        Ok(())
    }

    /// Inverse Hadamard (`D·H`) of an embedding row. No-op without a latent table.
    fn unfold_rows(&self, buf: &Handle, rows: usize, width: usize) -> Result<(), String> {
        let Some(h) = &self.hadamard else {
            return Ok(());
        };
        if !h.latent_embd {
            return Ok(());
        }
        let signs = h.signs(width)?;
        Ops::hadamard(&self.client, buf, signs, rows, width, h.block, true);
        Ok(())
    }

    fn weight(&self, name: &str) -> Result<&Weight, String> {
        self.weights
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    /// Q8-quantize an activation vector into the shared `qact` buffers for
    /// the matvecs that follow it. One quantization serves every matvec that
    /// reads the same vector.
    fn quantize_act(&self, x: &Handle, n: usize) {
        Ops::quantize_q8(&self.client, x, &self.qact, &self.qact_scale, n);
    }

    /// Quantized matvec against the current `qact` activation.
    fn matvec(&self, name: &str, out: &Handle) -> Result<(), String> {
        let w = self.weight(name)?;
        if w.format == QuantFormat::F32 {
            return Err(format!(
                "{name} is f32; matvec would read the quantized activation"
            ));
        }
        Ops::matvec(
            &self.client,
            w.format,
            &w.handle,
            &self.qact,
            &self.qact_scale,
            out,
            w.out_dim,
            w.in_dim,
        );
        Ok(())
    }

    /// One token of `act` (f32) against `name`. F32 weights read `act`; every
    /// other format quantizes it into `qact` first.
    fn matvec_act(&self, name: &str, act: &Handle, out: &Handle) -> Result<(), String> {
        let w = self.weight(name)?;
        if w.format == QuantFormat::F32 {
            Ops::matvec(
                &self.client,
                w.format,
                &w.handle,
                act,
                &self.qact_scale,
                out,
                w.out_dim,
                w.in_dim,
            );
        } else {
            self.quantize_act(act, w.in_dim);
            self.matvec(name, out)?;
        }
        Ok(())
    }

    pub fn device_weights_bytes(&self) -> usize {
        self.weights.values().map(|w| w.bytes).sum()
    }

    pub fn reset_state(&mut self) {
        let c = &self.client;
        let ctx = self.ctx;
        for (k, v) in self.kv_cache.values() {
            Ops::zero(c, k, ctx * N_KV * HEAD_DIM);
            Ops::zero(c, v, ctx * N_KV * HEAD_DIM);
        }
        for s in self.gdn_state.values() {
            Ops::zero(c, s, N_V_HEADS * GDN_DIM * GDN_DIM);
        }
        for r in self.conv_ring.values() {
            Ops::zero(c, r, 4 * CONV_CHANNELS);
        }
        self.kv_ops = 0;
        self.sampler_calls = 0;
    }

    /// Longest grid hit, written over the zeros from [`Self::reset_state`].
    /// A bad snapshot is dropped and the zeros stand, so prefill starts cold.
    fn restore_prefix(&mut self, ids: &[u32]) -> usize {
        let Some(cache) = self.prefix.as_mut() else {
            return 0;
        };
        let Some((n, snap)) = cache.longest(ids) else {
            return 0;
        };
        if let Err(e) = self.write_snapshot(&snap) {
            tracing::warn!(error = %e, "prefix restore failed");
            self.reset_state();
            return 0;
        }
        tracing::info!(tokens = n, "prefix cache hit");
        n
    }

    fn store_prefix(&mut self, ids: &[u32], n_tokens: usize) {
        if self.prefix.is_none() {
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
            cache.store_capture(ids, &capture);
        }
    }

    fn capture_prefix(&self, n_tokens: usize) -> Result<crate::prefix::Capture, String> {
        let k_elems = n_tokens * N_KV * HEAD_DIM;
        let mut kv_layers: Vec<usize> = self.kv_cache.keys().copied().collect();
        kv_layers.sort();
        let mut kv_k = Vec::with_capacity(kv_layers.len());
        let mut kv_v = Vec::with_capacity(kv_layers.len());
        for il in kv_layers {
            let (k, v) = &self.kv_cache[&il];
            kv_k.push((il, self.read_f32(k, k_elems)?));
            kv_v.push((il, self.read_f32(v, k_elems)?));
        }
        let mut linear: Vec<usize> = self.gdn_state.keys().copied().collect();
        linear.sort();
        let gdn_n = N_V_HEADS * GDN_DIM * GDN_DIM;
        let conv_n = 4 * CONV_CHANNELS;
        let mut gdn = Vec::with_capacity(linear.len());
        let mut conv = Vec::with_capacity(linear.len());
        for il in linear {
            gdn.push((il, self.read_f32(&self.gdn_state[&il], gdn_n)?));
            conv.push((il, self.read_f32(&self.conv_ring[&il], conv_n)?));
        }
        Ok(crate::prefix::Capture {
            n_tokens,
            kv_k,
            kv_v,
            gdn,
            conv,
            token: self.read_tok(),
        })
    }

    fn write_snapshot(&mut self, snap: &crate::prefix::Snapshot) -> Result<(), String> {
        // `reset_state` only queued the clears. Finish them before the copy, or
        // a clear can land on top of the restored prefix.
        let _ = self.client.read_one(self.tok_out.clone());
        let expect = snap.n_tokens as usize * N_KV * HEAD_DIM;
        let mut kv_layers: Vec<usize> = self.kv_cache.keys().copied().collect();
        kv_layers.sort();
        for il in kv_layers {
            let k = snap.kv_k(il)?;
            let v = snap.kv_v(il)?;
            if k.len() != expect || v.len() != expect {
                return Err(format!("kv layer {il} length"));
            }
            let (kh, vh) = {
                let (k, v) = &self.kv_cache[&il];
                (k.clone(), v.clone())
            };
            self.write_f32(&kh, &k);
            self.write_f32(&vh, &v);
        }
        let gdn_n = N_V_HEADS * GDN_DIM * GDN_DIM;
        let conv_n = 4 * CONV_CHANNELS;
        let mut linear: Vec<usize> = self.gdn_state.keys().copied().collect();
        linear.sort();
        for il in linear {
            let state = snap.gdn(il)?;
            let ring = snap.conv(il)?;
            if state.len() != gdn_n || ring.len() != conv_n {
                return Err(format!("gdn layer {il} length"));
            }
            let (sh, rh) = (self.gdn_state[&il].clone(), self.conv_ring[&il].clone());
            self.write_f32(&sh, &state);
            self.write_f32(&rh, &ring);
        }
        let tok = snap.token()?.to_le_bytes();
        self.client
            .write(&self.tok_out, Bytes::from_elems(tok.to_vec()));
        Ok(())
    }

    fn read_f32(&self, handle: &Handle, n: usize) -> Result<Vec<f32>, String> {
        let bytes: Vec<u8> = self
            .client
            .read_one(handle.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        let need = n * 4;
        if bytes.len() < need {
            return Err(format!(
                "device buffer has {} bytes, need {need}",
                bytes.len()
            ));
        }
        Ok(bytes[..need]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn write_f32(&self, handle: &Handle, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.client.write(handle, Bytes::from_elems(bytes));
    }

    pub fn set_ids(&mut self, ids: &[u32]) {
        let mut bytes = Vec::with_capacity(self.ctx * 4);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        bytes.resize(self.ctx * 4, 0);
        self.ids = self.client.create_from_slice(&bytes);
    }

    pub fn forward_for_test(&mut self, pos: usize) -> Result<(), String> {
        self.forward(pos)
    }

    fn forward(&mut self, pos: usize) -> Result<(), String> {
        let c = self.client.clone();
        let c = &c;
        let n = pos + 1;

        self.embed_at(c, pos)?;
        self.unfold_rows(&self.hidden, 1, self.n_embd)?;

        for il in 0..N_LAYER {
            let recurrent = (il + 1) % FULL_ATTN_INTERVAL != 0;
            let attn_norm = format!("blk.{il}.attn_norm.weight");
            let post_norm = format!("blk.{il}.post_attention_norm.weight");
            Ops::rms_norm_heads(
                c,
                &self.hidden,
                &self.weight(&attn_norm)?.handle,
                &self.norm,
                1,
                self.n_embd,
                self.n_embd,
                EPS,
            );

            if recurrent {
                self.delta_net_layer(il, pos, n)?;
            } else {
                let qname = format!("blk.{il}.attn_q.weight");
                if self.wants_fold(&qname) {
                    self.fold_rows(&self.norm, 1, self.n_embd)?;
                }
                self.quantize_act(&self.norm, self.n_embd);
                self.full_attn_layer(il, pos, n)?;
            }
            Ops::add_inplace(c, &self.hidden, &self.proj_out, self.n_embd);

            Ops::rms_norm_heads(
                c,
                &self.hidden,
                &self.weight(&post_norm)?.handle,
                &self.norm,
                1,
                self.n_embd,
                self.n_embd,
                EPS,
            );
            let gate = format!("blk.{il}.ffn_gate.weight");
            if self.wants_fold(&gate) {
                self.fold_rows(&self.norm, 1, self.n_embd)?;
            }
            self.quantize_act(&self.norm, self.n_embd);
            self.matvec(&gate, &self.gate)?;
            self.matvec(&format!("blk.{il}.ffn_up.weight"), &self.up)?;
            Ops::swiglu(c, &self.gate, &self.up, &self.mid, self.n_ff);
            let down = format!("blk.{il}.ffn_down.weight");
            if self.wants_fold(&down) {
                self.fold_rows(&self.mid, 1, self.n_ff)?;
            }
            self.quantize_act(&self.mid, self.n_ff);
            self.matvec(&down, &self.proj_out)?;
            Ops::add_inplace(c, &self.hidden, &self.proj_out, self.n_embd);
        }

        self.output_head()
    }

    fn output_head(&mut self) -> Result<(), String> {
        let c = self.client.clone();
        let c = &c;
        Ops::rms_norm_heads(
            c,
            &self.hidden,
            &self.weight("output_norm.weight")?.handle,
            &self.norm,
            1,
            self.n_embd,
            self.n_embd,
            EPS,
        );
        let head_name = self.output_name.clone();
        // A tied head is the latent embedding. It is not on the forward weight
        // list, but it was stored in that basis, so the residual is folded.
        let tied = self.hadamard.as_ref().is_some_and(|h| h.fold_head);
        if tied || self.wants_fold(&head_name) {
            self.fold_rows(&self.norm, 1, self.n_embd)?;
        }
        self.quantize_act(&self.norm, self.n_embd);
        let head = self.weight(&head_name)?;
        Ops::matvec(
            c,
            head.format,
            &head.handle,
            &self.qact,
            &self.qact_scale,
            &self.logits,
            head.out_dim,
            head.in_dim,
        );
        Ops::argmax(
            c,
            &self.logits,
            &self.argmax_vals,
            &self.argmax_idxs,
            &self.tok_out,
            self.n_vocab,
            ARGMAX_CHUNKS,
        );
        self.sampler_calls += 1;
        Ok(())
    }

    /// One projection for `count` token-major activations.
    ///
    /// Q4_K, Q5_K and Q6_K shapes the shared-tile kernel covers multiply the
    /// f32 activations directly. Q2_0 and PQ2_0 do too, after rounding to the
    /// Q8 codes decode's matvec consumes, so the two paths see the same
    /// activation. Ragged shapes quantize to Q8 and use the token-tile matmul.
    /// F32 is a GEMV per token. The dequantized matrix is never stored.
    fn project(
        &self,
        name: &str,
        act: &Handle,
        q: &Handle,
        qs: &Handle,
        out: &Handle,
        count: usize,
    ) -> Result<(), String> {
        let (fmt, handle, out_dim, in_dim) = {
            let w = self.weight(name)?;
            (w.format, w.handle.clone(), w.out_dim, w.in_dim)
        };
        let c = &self.client;
        match fmt {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K
                if Ops::prefill_gemm_covers(out_dim, in_dim, count) =>
            {
                Ops::kq_fma(c, fmt, &handle, act, out, out_dim, in_dim, count);
            }
            QuantFormat::Q2_0 | QuantFormat::PQ2_0
                if count >= Q2_TILE_MIN && Ops::prefill_gemm_covers(out_dim, in_dim, count) =>
            {
                let n = count * in_dim;
                Ops::quantize_q8(c, act, q, qs, n);
                Ops::dequant_q8(c, q, qs, &self.bqact, n);
                Ops::kq_fma(c, fmt, &handle, &self.bqact, out, out_dim, in_dim, count);
            }
            QuantFormat::Q4_K
            | QuantFormat::Q5_K
            | QuantFormat::Q6_K
            | QuantFormat::Q8_0
            | QuantFormat::Q4_0
            | QuantFormat::Q2_0
            | QuantFormat::PQ2_0 => {
                Ops::quantize_q8(c, act, q, qs, count * in_dim);
                Ops::matmul(c, fmt, &handle, q, qs, out, out_dim, in_dim, count);
            }
            QuantFormat::F32 => {
                for t in 0..count {
                    Ops::copy_f32(c, act, t * in_dim, &self.mid, 0, in_dim);
                    Ops::matvec(
                        c,
                        fmt,
                        &handle,
                        &self.mid,
                        &self.qact_scale,
                        &self.gate,
                        out_dim,
                        in_dim,
                    );
                    Ops::copy_f32(c, &self.gate, 0, out, t * out_dim, out_dim);
                }
            }
            other => {
                return Err(format!("{name}: no prefill matmul for {}", other.name));
            }
        }
        Ok(())
    }

    /// Layer-major prefill of `count` tokens starting at `start`. Projections
    /// are one matmul per tensor; the recurrent and attention state still
    /// advances one token at a time. Logits are written for the last token
    /// only — earlier positions are not sampled.
    fn forward_chunk(&mut self, start: usize, count: usize) -> Result<(), String> {
        if count == 0 || count > PREFILL_CHUNK {
            return Err(format!("prefill chunk {count} outside 1..={PREFILL_CHUNK}"));
        }
        let c = self.client.clone();
        let bh = self.bh.clone();
        let bn = self.bn.clone();
        let bq = self.bq.clone();
        let bqs = self.bqs.clone();
        let bproj = self.bproj.clone();
        for t in 0..count {
            self.embed_at(&c, start + t)?;
            Ops::copy_f32(&c, &self.hidden, 0, &bh, t * self.n_embd, self.n_embd);
        }
        // One butterfly for the chunk. A launch per token was dispatch, not math.
        self.unfold_rows(&bh, count, self.n_embd)?;

        for il in 0..N_LAYER {
            let recurrent = (il + 1) % FULL_ATTN_INTERVAL != 0;
            let attn_norm = self
                .weight(&format!("blk.{il}.attn_norm.weight"))?
                .handle
                .clone();
            Ops::rms_norm_heads(
                &c,
                &bh,
                &attn_norm,
                &bn,
                count,
                self.n_embd,
                self.n_embd,
                EPS,
            );
            if recurrent {
                self.prefill_delta(il, start, count)?;
            } else {
                if self.wants_fold(&format!("blk.{il}.attn_q.weight")) {
                    self.fold_rows(&bn, count, self.n_embd)?;
                }
                self.prefill_attn(il, start, count)?;
            }
            Ops::add_inplace(&c, &bh, &bproj, count * self.n_embd);

            let post = self
                .weight(&format!("blk.{il}.post_attention_norm.weight"))?
                .handle
                .clone();
            Ops::rms_norm_heads(&c, &bh, &post, &bn, count, self.n_embd, self.n_embd, EPS);
            if self.wants_fold(&format!("blk.{il}.ffn_gate.weight")) {
                self.fold_rows(&bn, count, self.n_embd)?;
            }
            let bo = self.bo.clone();
            let bo2 = self.bo2.clone();
            let bmid = self.bmid.clone();
            self.project(
                &format!("blk.{il}.ffn_gate.weight"),
                &bn,
                &bq,
                &bqs,
                &bo,
                count,
            )?;
            self.project(
                &format!("blk.{il}.ffn_up.weight"),
                &bn,
                &bq,
                &bqs,
                &bo2,
                count,
            )?;
            Ops::swiglu(&c, &bo, &bo2, &bmid, count * self.n_ff);
            if self.wants_fold(&format!("blk.{il}.ffn_down.weight")) {
                self.fold_rows(&bmid, count, self.n_ff)?;
            }
            self.project(
                &format!("blk.{il}.ffn_down.weight"),
                &bmid,
                &bq,
                &bqs,
                &bproj,
                count,
            )?;
            Ops::add_inplace(&c, &bh, &bproj, count * self.n_embd);
        }
        Ops::copy_f32(
            &c,
            &bh,
            (count - 1) * self.n_embd,
            &self.hidden,
            0,
            self.n_embd,
        );
        self.output_head()
    }

    fn prefill_delta(&mut self, il: usize, start: usize, count: usize) -> Result<(), String> {
        let c = self.client.clone();
        let bn = self.bn.clone();
        let bq = self.bq.clone();
        let bqs = self.bqs.clone();
        let bqkv = self.bqkv.clone();
        let bz = self.bz.clone();
        let bbeta = self.bbeta.clone();
        let balpha = self.balpha.clone();
        let bmid = self.bmid.clone();
        let bproj = self.bproj.clone();
        let qkv = format!("blk.{il}.attn_qkv.weight");
        let mixer = if self.wants_fold(&qkv) {
            // beta and alpha stay on the untransformed residual. The folded
            // copy is only the input of qkv and the gate.
            Ops::copy_f32(&c, &bn, 0, &bproj, 0, count * self.n_embd);
            self.fold_rows(&bproj, count, self.n_embd)?;
            bproj.clone()
        } else {
            bn.clone()
        };
        self.project(&qkv, &mixer, &bq, &bqs, &bqkv, count)?;
        self.project(
            &format!("blk.{il}.attn_gate.weight"),
            &mixer,
            &bq,
            &bqs,
            &bz,
            count,
        )?;
        self.project(
            &format!("blk.{il}.ssm_beta.weight"),
            &bn,
            &bq,
            &bqs,
            &bbeta,
            count,
        )?;
        self.project(
            &format!("blk.{il}.ssm_alpha.weight"),
            &bn,
            &bq,
            &bqs,
            &balpha,
            count,
        )?;

        let ring = self
            .conv_ring
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing conv ring for layer {il}"))?;
        let wconv = self
            .weight(&format!("blk.{il}.ssm_conv1d.weight"))?
            .handle
            .clone();
        let dt = self
            .weight(&format!("blk.{il}.ssm_dt.bias"))?
            .handle
            .clone();
        let a = self.weight(&format!("blk.{il}.ssm_a"))?.handle.clone();
        let norm_w = self
            .weight(&format!("blk.{il}.ssm_norm.weight"))?
            .handle
            .clone();
        let st = self
            .gdn_state
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing state for layer {il}"))?;
        let qscale = 1.0f32 / (GDN_DIM as f32).sqrt();
        Ops::gdn_chunk(
            &c,
            &bqkv,
            &bz,
            &bbeta,
            &balpha,
            &ring,
            &wconv,
            &dt,
            &a,
            &st,
            &norm_w,
            &bmid,
            start,
            count,
            CONV_CHANNELS,
            KEY_DIM,
            N_V_HEADS,
            EPS,
            qscale,
        );
        let ssm = format!("blk.{il}.ssm_out.weight");
        let gdn = self.hadamard.as_ref().and_then(|h| h.gdn);
        let ssm_in = if let Some((hd, nk, rep)) = gdn {
            Ops::gdn_regroup(&c, &bmid, &bz, count, hd, nk, rep);
            self.fold_rows(&bz, count, VALUE_DIM)?;
            bz
        } else {
            if self.wants_fold(&ssm) {
                self.fold_rows(&bmid, count, VALUE_DIM)?;
            }
            bmid
        };
        self.project(&ssm, &ssm_in, &bq, &bqs, &bproj, count)
    }

    fn prefill_attn(&mut self, il: usize, start: usize, count: usize) -> Result<(), String> {
        let c = self.client.clone();
        let bn = self.bn.clone();
        let bq = self.bq.clone();
        let bqs = self.bqs.clone();
        let bqkv = self.bqkv.clone();
        let bk = self.bk.clone();
        let bv = self.bv.clone();
        let bz = self.bz.clone();
        let bproj = self.bproj.clone();
        let q_dim = N_HEADS * HEAD_DIM * 2;
        let kv_dim = N_KV * HEAD_DIM;
        let attn_dim = N_HEADS * HEAD_DIM;
        self.project(
            &format!("blk.{il}.attn_q.weight"),
            &bn,
            &bq,
            &bqs,
            &bqkv,
            count,
        )?;
        self.project(
            &format!("blk.{il}.attn_k.weight"),
            &bn,
            &bq,
            &bqs,
            &bk,
            count,
        )?;
        self.project(
            &format!("blk.{il}.attn_v.weight"),
            &bn,
            &bq,
            &bqs,
            &bv,
            count,
        )?;
        let qn = self
            .weight(&format!("blk.{il}.attn_q_norm.weight"))?
            .handle
            .clone();
        let kn = self
            .weight(&format!("blk.{il}.attn_k_norm.weight"))?
            .handle
            .clone();
        let (kcache, vcache) = self
            .kv_cache
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for t in 0..count {
            let pos = start + t;
            Ops::copy_f32(&c, &bqkv, t * q_dim, &self.qfull, 0, q_dim);
            Ops::copy_f32(&c, &bk, t * kv_dim, &self.kraw, 0, kv_dim);
            Ops::copy_f32(&c, &bv, t * kv_dim, &self.vattn, 0, kv_dim);
            Ops::rms_norm_heads(
                &c,
                &self.qfull,
                &qn,
                &self.qnorm,
                N_HEADS,
                HEAD_DIM,
                HEAD_DIM * 2,
                EPS,
            );
            Ops::rms_norm_heads(
                &c,
                &self.kraw,
                &kn,
                &self.knorm,
                N_KV,
                HEAD_DIM,
                HEAD_DIM,
                EPS,
            );
            Ops::rope_apply(&c, &self.qnorm, N_HEADS, HEAD_DIM, ROPE_DIM, pos, ROPE_BASE);
            Ops::rope_apply(&c, &self.knorm, N_KV, HEAD_DIM, ROPE_DIM, pos, ROPE_BASE);
            Ops::kv_store(
                &c,
                &self.knorm,
                &self.vattn,
                &kcache,
                &vcache,
                pos,
                N_KV,
                HEAD_DIM,
                self.ctx,
            );
            self.kv_ops += 1;
            Ops::copy_f32(&c, &self.qnorm, 0, &self.bqnorm, t * attn_dim, attn_dim);
        }
        // One tiled launch for the chunk. Query t is cache position start+t,
        // so it attends 0..=start+t, the same window the per-token kernels used.
        // Decode picks the same launch once the cache is long enough to pay
        // for it (`CUBEK_DECODE_MIN`).
        let bqnorm = self.bqnorm.clone();
        let battn = self.battn.clone();
        Ops::attn_cubek_prefill(
            &c,
            &bqnorm,
            &kcache,
            &vcache,
            &battn,
            N_HEADS,
            N_KV,
            HEAD_DIM,
            count,
            start + count,
            scale,
            &mut self.attn_scratch,
        )?;
        for t in 0..count {
            Ops::copy_f32(&c, &bqkv, t * q_dim, &self.qfull, 0, q_dim);
            Ops::copy_f32(&c, &self.battn, t * attn_dim, &self.attn_raw, 0, attn_dim);
            Ops::attn_gate(
                &c,
                &self.attn_raw,
                &self.qfull,
                &self.attn_gated,
                N_HEADS,
                HEAD_DIM,
            );
            Ops::copy_f32(&c, &self.attn_gated, 0, &bz, t * attn_dim, attn_dim);
        }
        let out_name = format!("blk.{il}.attn_output.weight");
        if self.wants_fold(&out_name) {
            self.fold_rows(&bz, count, attn_dim)?;
        }
        self.project(&out_name, &bz, &bq, &bqs, &bproj, count)
    }

    fn full_attn_layer(&mut self, il: usize, pos: usize, n: usize) -> Result<(), String> {
        let cl = self.client.clone();
        let c = &cl;
        self.matvec(&format!("blk.{il}.attn_q.weight"), &self.qfull)?;
        self.matvec(&format!("blk.{il}.attn_k.weight"), &self.kraw)?;
        self.matvec(&format!("blk.{il}.attn_v.weight"), &self.vattn)?;

        Ops::rms_norm_heads(
            c,
            &self.qfull,
            &self.weight(&format!("blk.{il}.attn_q_norm.weight"))?.handle,
            &self.qnorm,
            N_HEADS,
            HEAD_DIM,
            HEAD_DIM * 2,
            EPS,
        );
        Ops::rms_norm_heads(
            c,
            &self.kraw,
            &self.weight(&format!("blk.{il}.attn_k_norm.weight"))?.handle,
            &self.knorm,
            N_KV,
            HEAD_DIM,
            HEAD_DIM,
            EPS,
        );
        Ops::rope_apply(c, &self.qnorm, N_HEADS, HEAD_DIM, ROPE_DIM, pos, ROPE_BASE);
        Ops::rope_apply(c, &self.knorm, N_KV, HEAD_DIM, ROPE_DIM, pos, ROPE_BASE);

        let (kcache, vcache) = self
            .kv_cache
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?;
        Ops::kv_store(
            c,
            &self.knorm,
            &self.vattn,
            &kcache,
            &vcache,
            pos,
            N_KV,
            HEAD_DIM,
            self.ctx,
        );
        self.kv_ops += 1;

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        // Long-context decode goes through the cubek launch, which wins from
        // 128 positions up. Below that the handrolled trio is faster. Both
        // paths compute causal softmax(q k^T) v; the Q-gate is applied below
        // in either case.
        if n >= CUBEK_DECODE_MIN {
            Ops::attn_cubek(
                c,
                &self.qnorm,
                &kcache,
                &vcache,
                &self.attn_raw,
                N_HEADS,
                N_KV,
                HEAD_DIM,
                n,
                scale,
                &mut self.attn_scratch,
            )?;
        } else {
            Ops::attn_scores(
                c,
                &self.qnorm,
                &kcache,
                &self.scores,
                N_HEADS,
                N_KV,
                HEAD_DIM,
                n,
                self.ctx,
                scale,
                0,
            );
            Ops::attn_softmax(c, &self.scores, N_HEADS, n, self.ctx, 0);
            Ops::attn_output(
                c,
                &self.scores,
                &vcache,
                &self.attn_raw,
                N_HEADS,
                N_KV,
                HEAD_DIM,
                n,
                self.ctx,
                0,
            );
        }
        Ops::attn_gate(
            c,
            &self.attn_raw,
            &self.qfull,
            &self.attn_gated,
            N_HEADS,
            HEAD_DIM,
        );
        // Same fold the chunk applies: this projection is on the Hadamard
        // list, and skipping it is what made layer 3 disagree with prefill.
        let out_name = format!("blk.{il}.attn_output.weight");
        let attn_dim = N_HEADS * HEAD_DIM;
        if self.wants_fold(&out_name) {
            self.fold_rows(&self.attn_gated, 1, attn_dim)?;
        }
        self.quantize_act(&self.attn_gated, attn_dim);
        self.matvec(&out_name, &self.proj_out)
    }

    fn embed_at(&self, c: &Client, idx: usize) -> Result<(), String> {
        let emb = self.weight("token_embd.weight")?;
        let words = emb.bytes.div_ceil(4);
        match emb.format {
            QuantFormat::Q6_K => Ops::embed_q6k(
                c,
                &self.ids,
                self.ctx,
                idx,
                &emb.handle,
                words,
                &self.hidden,
                self.n_embd,
            ),
            QuantFormat::Q2_0 | QuantFormat::PQ2_0 => Ops::embed_q2(
                c,
                emb.format,
                &self.ids,
                self.ctx,
                idx,
                &emb.handle,
                words,
                &self.hidden,
                self.n_embd,
            ),
            other => {
                return Err(format!(
                    "token_embd.weight: no embedding kernel for {}",
                    other.name
                ));
            }
        }
        Ok(())
    }

    fn delta_net_layer(&mut self, il: usize, pos: usize, _n: usize) -> Result<(), String> {
        let cl = self.client.clone();
        let c = &cl;
        let qkv = format!("blk.{il}.attn_qkv.weight");
        if self.wants_fold(&qkv) {
            Ops::copy_f32(c, &self.norm, 0, &self.mid, 0, self.n_embd);
            self.fold_rows(&self.mid, 1, self.n_embd)?;
            self.quantize_act(&self.mid, self.n_embd);
        } else {
            self.quantize_act(&self.norm, self.n_embd);
        }
        self.matvec(&qkv, &self.qkv)?;
        self.matvec(&format!("blk.{il}.attn_gate.weight"), &self.z)?;
        // beta and alpha are f32, and they read the untransformed residual.
        // `matvec` would hand them the quantized qkv activation.
        self.matvec_act(
            &format!("blk.{il}.ssm_beta.weight"),
            &self.norm,
            &self.beta_in,
        )?;
        self.matvec_act(
            &format!("blk.{il}.ssm_alpha.weight"),
            &self.norm,
            &self.alpha_in,
        )?;

        let ring = self
            .conv_ring
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing conv ring for layer {il}"))?;
        let wconv = self.weight(&format!("blk.{il}.ssm_conv1d.weight"))?;
        Ops::conv1d_silu(
            c,
            &self.qkv,
            &ring,
            &wconv.handle,
            &self.conv_q,
            &self.conv_k,
            &self.conv_v,
            pos,
            CONV_CHANNELS,
            KEY_DIM,
        );

        let qscale = 1.0f32 / (GDN_DIM as f32).sqrt();
        Ops::l2norm_heads(
            c,
            &self.conv_q,
            &self.gdn_q,
            N_K_HEADS,
            GDN_DIM,
            EPS,
            qscale,
        );
        Ops::l2norm_heads(c, &self.conv_k, &self.gdn_k, N_K_HEADS, GDN_DIM, EPS, 1.0);

        Ops::gdn_gates(
            c,
            &self.beta_in,
            &self.alpha_in,
            &self.weight(&format!("blk.{il}.ssm_dt.bias"))?.handle,
            &self.weight(&format!("blk.{il}.ssm_a"))?.handle,
            &self.decay,
            &self.beta,
            N_V_HEADS,
        );

        let st = self
            .gdn_state
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing state for layer {il}"))?;
        Ops::gdn_step(
            c,
            &self.gdn_q,
            &self.gdn_k,
            &self.conv_v,
            &st,
            &self.gdn_y,
            &self.decay,
            &self.beta,
            N_V_HEADS,
            GDN_DIM,
        );
        Ops::gdn_norm(
            c,
            &self.gdn_y,
            &self.gdn_inv,
            &self.weight(&format!("blk.{il}.ssm_norm.weight"))?.handle,
            &self.z,
            &self.gdn_norm,
            N_V_HEADS,
            GDN_DIM,
            EPS,
        );
        let ssm = format!("blk.{il}.ssm_out.weight");
        let gdn = self.hadamard.as_ref().and_then(|h| h.gdn);
        if let Some((hd, nk, rep)) = gdn {
            Ops::gdn_regroup(c, &self.gdn_norm, &self.mid, 1, hd, nk, rep);
            self.fold_rows(&self.mid, 1, VALUE_DIM)?;
            self.quantize_act(&self.mid, VALUE_DIM);
        } else {
            if self.wants_fold(&ssm) {
                self.fold_rows(&self.gdn_norm, 1, VALUE_DIM)?;
            }
            self.quantize_act(&self.gdn_norm, VALUE_DIM);
        }
        self.matvec(&ssm, &self.proj_out)
    }

    pub fn read_tok(&self) -> u32 {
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

    pub fn read_ids(&self) -> Vec<u32> {
        let bytes: Vec<u8> = self
            .client
            .read_one(self.ids.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn top_logits(&self, k: usize) -> Vec<(u32, f32)> {
        let bytes: Vec<u8> = self
            .client
            .read_one(self.logits.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        let mut vals: Vec<(u32, f32)> = bytes
            .chunks_exact(4)
            .enumerate()
            .map(|(i, c)| (i as u32, f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        vals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vals.truncate(k);
        vals
    }

    /// The next token. A greedy request keeps the GPU argmax. Anything else
    /// reads the logits the matvec just wrote. A reasoning budget that has
    /// run out forces the closing think token instead of either.
    fn pick_token(
        &mut self,
        sampler: &mut crate::Sampler,
        generated: &[u32],
        history: &[u32],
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
        let mut logits = self.read_f32(&self.logits, self.n_vocab)?;
        Ok(sampler.sample(&mut logits, history, self.eos_id))
    }

    /// Generation, calling `on_token` for every emitted token. Returning
    /// `false` stops generation at the next token boundary (client disconnect
    /// or deadline); the report's `stop_reason` then says `Cancelled`.
    ///
    /// A non-greedy request that fully hits the prefix cache prefills cold.
    /// The snapshot stores the greedy argmax, not the logits, and the
    /// recurrent state cannot be rewound to recompute them.
    pub fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        let max_tokens = options.max_tokens;
        if prompt_ids.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt_ids.len() + max_tokens > self.ctx {
            return Err(format!(
                "prompt {} + max_tokens {} exceeds context {}",
                prompt_ids.len(),
                max_tokens,
                self.ctx
            ));
        }
        self.reset_state();
        self.set_ids(prompt_ids);
        let mut sampler = crate::Sampler::new(options.sample.clone());
        let mut resume = self.restore_prefix(prompt_ids);
        let first_forced =
            crate::sample::reasoning_force(&[], options.reasoning_budget, options.think_end)
                .is_some();
        if !sampler.is_greedy()
            && !first_forced
            && resume >= prompt_ids.len()
            && !prompt_ids.is_empty()
        {
            self.reset_state();
            resume = 0;
        }

        let prefill_start = Instant::now();
        let prompt_len = prompt_ids.len();
        let mut prefilled = resume;
        let chunk = PREFILL_CHUNK;
        let mut chunk_idx = 0usize;
        while prefilled < prompt_len {
            let count = chunk.min(prompt_len - prefilled);
            let t0 = Instant::now();
            let span = tracing::info_span!("prefill_chunk", chunk = chunk_idx, tokens = count);
            let _guard = span.enter();
            self.forward_chunk(prefilled, count)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            tracing::info!(chunk = chunk_idx, tokens = count, ms, "prefill chunk done");
            if !quiet {
                println!(
                    "prefill chunk={} tokens={} ms={:.2} tok_s={:.2} kv_ops={} sampler_calls={}",
                    chunk_idx,
                    count,
                    ms,
                    count as f64 / (ms / 1000.0),
                    self.kv_ops,
                    self.sampler_calls
                );
            }
            prefilled += count;
            chunk_idx += 1;
            // The device state is consistent at a chunk end. A grid boundary
            // there is the next request's resume point, including a prompt
            // that ends on the grid.
            if prefilled.is_multiple_of(crate::prefix::GRID) {
                self.store_prefix(prompt_ids, prefilled);
            }
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        let mut vram_peak_mb = vram_used_mb();

        // decode: the first generated token belongs at position prompt_len
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut last_tok = self.pick_token(&mut sampler, &generated, &history, options)?;
        generated.push(last_tok);
        history.push(last_tok);
        let mut stop = crate::StopReason::MaxTokens;
        if !on_token(last_tok) {
            stop = crate::StopReason::Cancelled;
        } else if last_tok == self.eos_id {
            stop = crate::StopReason::Eos;
        }
        if max_tokens > 1 && stop == crate::StopReason::MaxTokens {
            Ops::set_id(&self.client, &self.ids, self.ctx, prompt_len, last_tok);
        }
        let mut decode_total_ms = 0.0f64;
        let mut steps_timed = 0usize;

        for step in 0..max_tokens.saturating_sub(1) {
            if stop != crate::StopReason::MaxTokens {
                break;
            }
            let pos = prompt_len + step;
            let t0 = Instant::now();
            let span = tracing::info_span!("decode_step", step);
            let _guard = span.enter();
            Ops::set_id(&self.client, &self.ids, self.ctx, pos, last_tok);
            self.forward(pos)?;
            let tok = self.pick_token(&mut sampler, &generated, &history, options)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if !quiet {
                println!(
                    "step {} token={} decode_ms={:.2} tok_s={:.2} kv_ops={} sampler_calls={} vram_mb={:.0}",
                    step + 1,
                    tok,
                    ms,
                    1000.0 / ms,
                    self.kv_ops,
                    self.sampler_calls,
                    vram_used_mb()
                );
            }
            tracing::info!(step = step + 1, token = tok, ms, "decode step done");
            vram_peak_mb = vram_peak_mb.max(vram_used_mb());
            decode_total_ms += ms;
            steps_timed += 1;
            generated.push(tok);
            history.push(tok);
            last_tok = tok;
            if tok == self.eos_id {
                stop = crate::StopReason::Eos;
                break;
            }
            if !on_token(tok) {
                stop = crate::StopReason::Cancelled;
                break;
            }
        }
        let _ = last_tok;
        vram_peak_mb = vram_peak_mb.max(vram_used_mb());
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
        let prefill_tok_s = if prefill_ms > 0.0 {
            prompt_len as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenReport {
            prompt_tokens: prompt_len,
            gen_tokens: generated.len(),
            generated,
            prefill_ms,
            prefill_tok_s,
            decode_ms_per_tok,
            decode_tok_s,
            kv_ops: self.kv_ops,
            sampler_calls: self.sampler_calls,
            prefix_cached: resume,
            vram_peak_mb,
            stop_reason: stop,
        })
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<GenReport, String> {
        self.generate_stream(
            prompt_ids,
            &crate::GenerateOptions::greedy(max_tokens),
            quiet,
            |_| true,
        )
    }

    pub fn warmup(&mut self, prompt_ids: &[u32]) -> Result<(), String> {
        let max = prompt_ids.len().min(16);
        self.generate(&prompt_ids[..max], 2, true)?;
        Ok(())
    }

    pub fn decode_text(&self, ids: &[u32], tok: &hoshino_text::PromptTokenizer) -> String {
        tok.decode(ids)
    }

    // CPU reference check for one tensor row (used by tests)
    pub fn row_ref(&self, name: &str, row: usize) -> Result<Vec<f32>, String> {
        let _ = quant::Q4_K_BLOCK_BYTES;
        let _ = row;
        let _ = name;
        Err("unused".into())
    }
}

pub use crate::GenReport;

pub fn eos_from_gguf(gguf: &GgufFile) -> u32 {
    metadata_u64(&gguf.metadata, "tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32
}
