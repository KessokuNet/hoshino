use super::hadamard::Hadamard;
use crate::ModelArch;
use hoshino_gguf::loader::{GgufFile, metadata_u64};
use hoshino_kernels::backend::{self, Tensor};
use hoshino_kernels::ops::Ops;
use hoshino_kernels::quant;
use hoshino_num::QuantFormat;

/// One device buffer. Kernels still index it as raw words; Burn owns the allocation.
type Buf = Tensor<1>;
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

pub fn vulkan_device() -> burn::tensor::Device {
    backend::vulkan_device()
}

#[derive(Clone)]
pub struct Weight {
    pub handle: Buf,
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
    pub fn new(_gguf: &GgufFile, eos_id: u32) -> Self {
        Self { inf: None, eos_id }
    }

    pub fn setup(
        &mut self,
        gguf: &GgufFile,
        ctx: usize,
        cfg: &crate::TrunkConfig,
    ) -> Result<(), String> {
        let path = gguf.path.clone();
        let inf = Inference::load(&path, gguf, ctx, self.eos_id, cfg)?;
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
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate_stream(prompt_ids, options, quiet, on_token)
    }

    pub fn decode_text(&self, _ids: &[u32], _tok: &hoshino_text::PromptTokenizer) -> String {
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
    /// Where the activations live. KV moves off this device in the host-RAM split.
    device: burn::tensor::Device,
    pub ctx: usize,
    pub eos_id: u32,
    weights: HashMap<String, Weight>,
    ids: Buf,
    tok_out: Buf,
    // activations, allocated once
    hidden: Buf,
    norm: Buf,
    proj_out: Buf,
    gate: Buf,
    up: Buf,
    mid: Buf,
    /// Allocated with the other activations. The down projection writes `proj_out`.
    #[allow(dead_code)]
    ffn_out: Buf,
    // attention
    qfull: Buf,
    qnorm: Buf,
    kraw: Buf,
    knorm: Buf,
    vattn: Buf,
    attn_raw: Buf,
    attn_gated: Buf,
    scores: Buf,
    // normed queries and cubek's prefill output, token-major
    bqnorm: Buf,
    battn: Buf,
    // prefill scratch, token-major, one slot per PREFILL_CHUNK token
    bh: Buf,
    bn: Buf,
    bq: Buf,
    bqs: Buf,
    /// Q8-rounded activations for the Q2/PQ2 prefill tile, which dots f32.
    bqact: Buf,
    bproj: Buf,
    bqkv: Buf,
    bz: Buf,
    bk: Buf,
    bv: Buf,
    bkn: Buf,
    bbeta: Buf,
    balpha: Buf,
    bo: Buf,
    bo2: Buf,
    bmid: Buf,
    // gated delta net
    qkv: Buf,
    z: Buf,
    beta_in: Buf,
    alpha_in: Buf,
    beta: Buf,
    decay: Buf,
    conv_q: Buf,
    conv_k: Buf,
    conv_v: Buf,
    gdn_q: Buf,
    gdn_k: Buf,
    gdn_y: Buf,
    gdn_inv: Buf,
    gdn_norm: Buf,
    // quantized activation (Q8 values + per-32-block scales); every matvec
    // reads the activation through these two buffers
    qact: Buf,
    qact_scale: Buf,
    // output
    logits: Buf,
    argmax_vals: Buf,
    argmax_idxs: Buf,
    // per layer state
    kv_cache: HashMap<usize, (Buf, Buf)>,
    /// Positions `[0, kv_gpu)` are attended from the device cache. Equal to
    /// `ctx` when the host tier is off, so the split costs nothing when unused.
    ///
    /// A long context does not fit in VRAM beside the weights. The device
    /// buffers hold only the first `kv_gpu` rows; a write at `p >= kv_gpu`
    /// lands in `kv_host` instead, and the attention for that query merges a
    /// device partial over `[0, kv_gpu)` with a host partial over the rest.
    kv_gpu: usize,
    host_k: Option<Buf>,
    host_v: Option<Buf>,
    /// K and V from position `kv_gpu` on, row-major `[ctx - kv_gpu, N_KV,
    /// HEAD_DIM]`. Empty when the split is off.
    kv_host: HashMap<usize, (Vec<f32>, Vec<f32>)>,
    gdn_state: HashMap<usize, Buf>,
    conv_ring: HashMap<usize, Buf>,
    pub kv_ops: u64,
    pub sampler_calls: u64,
    n_embd: usize,
    n_ff: usize,
    n_vocab: usize,
    output_name: String,
    hadamard: Option<Hadamard>,
    prefix: Option<crate::prefix::Cache>,
    /// Tokens the device state already holds, so a warm turn steps only its new
    /// tail instead of the whole conversation.
    stepped: crate::stepped::Stepped,
}

fn alloc_f32(device: &burn::tensor::Device, n: usize) -> Buf {
    backend::alloc_f32(device, n)
}

/// How many leading KV positions stay on the device. The `--kv-gpu-ctx`
/// cut; absent or at least `ctx` keeps everything on the device.
fn kv_gpu_positions(ctx: usize, override_ctx: Option<usize>) -> Result<usize, String> {
    let Some(g) = override_ctx else {
        return Ok(ctx);
    };
    if g == 0 {
        return Err("--kv-gpu-ctx must leave at least one position on the device".into());
    }
    Ok(g.min(ctx))
}

/// Join a device attention partial with a host one.
///
/// `scores` holds the unnormalized device scores for the first `gpu_rows`
/// positions, strided by `ctx` per head. `out_gpu` is the softmax over just
/// those, and `k_host`/`v_host` the rows the device did not attend,
/// token-major `[host_rows, n_kv, head_dim]`. The result is the softmax over
/// both windows: each partial is rescaled by the share of the denominator its
/// own max accounts for.
fn merge_attention(
    q: &[f32],
    scores: &[f32],
    out_gpu: &[f32],
    k_host: &[f32],
    v_host: &[f32],
    gpu_rows: usize,
    host_rows: usize,
    ctx: usize,
    scale: f32,
) -> Vec<f32> {
    let group = N_HEADS / N_KV;
    let mut out = vec![0.0f32; N_HEADS * HEAD_DIM];
    for h in 0..N_HEADS {
        let kv = h / group;
        let mut max_gpu = f32::NEG_INFINITY;
        for t in 0..gpu_rows {
            max_gpu = max_gpu.max(scores[h * ctx + t]);
        }
        let mut sum_gpu = 0.0f32;
        for t in 0..gpu_rows {
            sum_gpu += (scores[h * ctx + t] - max_gpu).exp();
        }
        let mut max_cpu = f32::NEG_INFINITY;
        let mut dots = vec![0.0f32; host_rows];
        for t in 0..host_rows {
            let mut dot = 0.0f32;
            for d in 0..HEAD_DIM {
                dot += q[h * HEAD_DIM + d] * k_host[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
            }
            dots[t] = dot * scale;
            max_cpu = max_cpu.max(dots[t]);
        }
        let max = max_gpu.max(max_cpu);
        let m_gpu = (max_gpu - max).exp() * sum_gpu;
        let mut m_cpu = 0.0f32;
        for dot in &mut dots {
            *dot = (*dot - max).exp();
            m_cpu += *dot;
        }
        let denom = m_gpu + m_cpu;
        for d in 0..HEAD_DIM {
            let mut acc = out_gpu[h * HEAD_DIM + d] * m_gpu;
            for t in 0..host_rows {
                acc += dots[t] * v_host[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
            }
            out[h * HEAD_DIM + d] = acc / denom;
        }
    }
    out
}

fn same(gguf: &GgufFile, key: &str, want: usize) -> Result<(), String> {
    if let Some(v) = metadata_u64(&gguf.metadata, key) {
        if v as usize != want {
            return Err(format!("{key} is {v}, this build runs {want}"));
        }
    }
    Ok(())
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
    pub fn load(
        path: &Path,
        gguf: &GgufFile,
        ctx: usize,
        eos_id: u32,
        cfg: &crate::TrunkConfig,
    ) -> Result<Self, String> {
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
        if n_ff < CONV_CHANNELS || !n_ff.is_multiple_of(32) || !n_embd.is_multiple_of(32) {
            return Err(format!(
                "qwen35 shape embd={n_embd} ffn={n_ff} is not a multiple of 32, or ffn is narrower than the conv"
            ));
        }
        let device = backend::vulkan_device();

        let mut weights = HashMap::new();
        for t in &gguf.tensors {
            let in_dim = t.shape[0] as usize;
            let out_dim = if t.shape.len() > 1 {
                t.shape[1] as usize
            } else {
                1
            };
            // One spare word past the tensor end: the Q6_K/Q8_0/Q4_0 block
            // loaders read across word boundaries (`hoshino_num::cube::word_at`).
            let mut padded = gguf.read_tensor_bytes_at(t)?;
            padded.extend_from_slice(&[0u8; 4]);
            let handle = backend::upload_bytes(&device, &padded);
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

        let ids = backend::upload_bytes(&device, &vec![0u8; ctx * 4]);
        let tok_out = backend::upload_bytes(&device, &[0u8; 4]);
        let kv_gpu = kv_gpu_positions(ctx, cfg.kv_gpu_ctx)?;

        let mut kv_cache = HashMap::new();
        let mut kv_host = HashMap::new();
        let mut state = HashMap::new();
        let mut ring = HashMap::new();
        // The attention kernels index the cache token-major, so the device
        // tier can be exactly as wide as the positions it serves.
        let kv_elems = kv_gpu * N_KV * HEAD_DIM;
        for il in 0..N_LAYER {
            if (il + 1) % FULL_ATTN_INTERVAL == 0 {
                let k = backend::zero(alloc_f32(&device, kv_elems), kv_elems);
                let v = backend::zero(alloc_f32(&device, kv_elems), kv_elems);
                kv_cache.insert(il, (k, v));
                if kv_gpu < ctx {
                    let hn = (ctx - kv_gpu) * N_KV * HEAD_DIM;
                    kv_host.insert(il, (vec![0.0; hn], vec![0.0; hn]));
                }
            } else {
                let sn = N_V_HEADS * GDN_DIM * GDN_DIM;
                let rn = 4 * CONV_CHANNELS;
                let s = backend::zero(alloc_f32(&device, sn), sn);
                let r = backend::zero(alloc_f32(&device, rn), rn);
                state.insert(il, s);
                ring.insert(il, r);
            }
        }

        let output_name = if weights.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let n_vocab = weights.get(output_name).map(|w| w.out_dim).unwrap_or(VOCAB);
        let hadamard =
            Hadamard::from_gguf(gguf, &device, N_LAYER, (VALUE_DIM, N_V_HEADS, N_K_HEADS))?;
        let hadamard_v = metadata_u64(&gguf.metadata, "prism.hadamard.version").unwrap_or(0);
        let arch = format!(
            "qwen35 embd={n_embd} ff={n_ff} vocab={n_vocab} layers={N_LAYER} heads={N_HEADS} kv={N_KV} hd={HEAD_DIM} kh={N_K_HEADS} vh={N_V_HEADS} gdn={GDN_DIM} conv={CONV_CHANNELS} full={FULL_ATTN_INTERVAL} hadamard={hadamard_v}"
        );
        let prefix = crate::prefix::Cache::open(path, gguf, &arch, &cfg.prefix);
        let host_elems = (ctx - kv_gpu) * N_KV * HEAD_DIM;
        let inf = Self {
            device: device.clone(),
            ctx,
            eos_id,
            weights,
            ids,
            tok_out,
            hidden: alloc_f32(&device, n_embd),
            norm: alloc_f32(&device, n_embd),
            proj_out: alloc_f32(&device, n_embd),
            gate: alloc_f32(&device, n_ff),
            up: alloc_f32(&device, n_ff),
            mid: alloc_f32(&device, n_ff),
            ffn_out: alloc_f32(&device, n_embd),
            qfull: alloc_f32(&device, N_HEADS * HEAD_DIM * 2),
            qnorm: alloc_f32(&device, N_HEADS * HEAD_DIM),
            kraw: alloc_f32(&device, N_KV * HEAD_DIM),
            knorm: alloc_f32(&device, N_KV * HEAD_DIM),
            vattn: alloc_f32(&device, N_KV * HEAD_DIM),
            attn_raw: alloc_f32(&device, N_HEADS * HEAD_DIM),
            attn_gated: alloc_f32(&device, N_HEADS * HEAD_DIM),
            scores: alloc_f32(&device, N_HEADS * ctx),
            bqnorm: alloc_f32(&device, PREFILL_CHUNK * N_HEADS * HEAD_DIM),
            battn: alloc_f32(&device, PREFILL_CHUNK * N_HEADS * HEAD_DIM),
            bh: alloc_f32(&device, PREFILL_CHUNK * n_embd),
            bn: alloc_f32(&device, PREFILL_CHUNK * n_embd),
            bq: alloc_f32(&device, PREFILL_CHUNK * n_ff),
            bqs: alloc_f32(&device, PREFILL_CHUNK * (n_ff / 32)),
            bqact: alloc_f32(&device, PREFILL_CHUNK * n_ff),
            bproj: alloc_f32(&device, PREFILL_CHUNK * n_embd),
            bqkv: alloc_f32(&device, PREFILL_CHUNK * CONV_CHANNELS),
            bz: alloc_f32(&device, PREFILL_CHUNK * VALUE_DIM),
            bk: alloc_f32(&device, PREFILL_CHUNK * N_KV * HEAD_DIM),
            bv: alloc_f32(&device, PREFILL_CHUNK * N_KV * HEAD_DIM),
            bkn: alloc_f32(&device, PREFILL_CHUNK * N_KV * HEAD_DIM),
            bbeta: alloc_f32(&device, PREFILL_CHUNK * N_V_HEADS),
            balpha: alloc_f32(&device, PREFILL_CHUNK * N_V_HEADS),
            bo: alloc_f32(&device, PREFILL_CHUNK * n_ff),
            bo2: alloc_f32(&device, PREFILL_CHUNK * n_ff),
            bmid: alloc_f32(&device, PREFILL_CHUNK * n_ff),
            qkv: alloc_f32(&device, CONV_CHANNELS),
            z: alloc_f32(&device, VALUE_DIM),
            beta_in: alloc_f32(&device, N_V_HEADS),
            alpha_in: alloc_f32(&device, N_V_HEADS),
            beta: alloc_f32(&device, N_V_HEADS),
            decay: alloc_f32(&device, N_V_HEADS),
            conv_q: alloc_f32(&device, KEY_DIM),
            conv_k: alloc_f32(&device, KEY_DIM),
            conv_v: alloc_f32(&device, VALUE_DIM),
            gdn_q: alloc_f32(&device, KEY_DIM),
            gdn_k: alloc_f32(&device, KEY_DIM),
            gdn_y: alloc_f32(&device, VALUE_DIM),
            gdn_inv: alloc_f32(&device, N_V_HEADS),
            gdn_norm: alloc_f32(&device, VALUE_DIM),
            qact: alloc_f32(&device, n_ff),
            qact_scale: alloc_f32(&device, n_ff / 32),
            logits: alloc_f32(&device, n_vocab),
            argmax_vals: alloc_f32(&device, ARGMAX_CHUNKS),
            argmax_idxs: alloc_f32(&device, ARGMAX_CHUNKS),
            kv_cache,
            kv_gpu,
            host_k: (kv_gpu < ctx).then(|| alloc_f32(&device, host_elems)),
            host_v: (kv_gpu < ctx).then(|| alloc_f32(&device, host_elems)),
            kv_host,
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
            stepped: Default::default(),
        };
        Ok(inf)
    }

    fn wants_fold(&self, name: &str) -> bool {
        self.hadamard
            .as_ref()
            .is_some_and(|h| h.folded.contains(name))
    }

    /// Forward Hadamard of `rows` contiguous vectors of `width`.
    fn fold_rows(&self, buf: Buf, rows: usize, width: usize) -> Result<Buf, String> {
        let Some(h) = &self.hadamard else {
            return Ok(buf);
        };
        let signs = h.signs(width)?.clone();
        let block = h.block;
        let after = h.signs_after;
        Ok(backend::hadamard(buf, signs, rows, width, block, after))
    }

    /// Inverse Hadamard (`D·H`) of an embedding row. No-op without a latent table.
    fn unfold_rows(&self, buf: Buf, rows: usize, width: usize) -> Result<Buf, String> {
        let Some(h) = &self.hadamard else {
            return Ok(buf);
        };
        if !h.latent_embd {
            return Ok(buf);
        }
        let signs = h.signs(width)?.clone();
        let block = h.block;
        Ok(backend::hadamard(buf, signs, rows, width, block, true))
    }

    fn weight(&self, name: &str) -> Result<&Weight, String> {
        self.weights
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    /// Q8-quantize an activation vector into the shared `qact` buffers for
    /// the matvecs that follow it. One quantization serves every matvec that
    /// reads the same vector.
    fn quantize_act(&mut self, x: Buf, n: usize) {
        let (q, scale) = backend::quantize_q8(x, self.qact.clone(), self.qact_scale.clone(), n);
        self.qact = q;
        self.qact_scale = scale;
    }

    /// Quantized matvec against the current `qact` activation.
    fn matvec(&self, name: &str, out: Buf) -> Result<Buf, String> {
        let w = self.weight(name)?;
        if w.format == QuantFormat::F32 {
            return Err(format!(
                "{name} is f32; matvec would read the quantized activation"
            ));
        }
        Ok(backend::matvec(
            w.format.kind,
            w.handle.clone(),
            self.qact.clone(),
            self.qact_scale.clone(),
            out,
            w.out_dim,
            w.in_dim,
        ))
    }

    /// One token of `act` (f32) against `name`. F32 weights read `act`; every
    /// other format quantizes it into `qact` first.
    fn matvec_act(&mut self, name: &str, act: Buf, out: Buf) -> Result<Buf, String> {
        let (kind, weight, out_dim, in_dim, f32_weight) = {
            let w = self.weight(name)?;
            (
                w.format.kind,
                w.handle.clone(),
                w.out_dim,
                w.in_dim,
                w.format == QuantFormat::F32,
            )
        };
        if f32_weight {
            Ok(backend::matvec(
                kind,
                weight,
                act,
                self.qact_scale.clone(),
                out,
                out_dim,
                in_dim,
            ))
        } else {
            self.quantize_act(act, in_dim);
            self.matvec(name, out)
        }
    }

    pub fn device_weights_bytes(&self) -> usize {
        self.weights.values().map(|w| w.bytes).sum()
    }

    pub fn reset_state(&mut self) {
        // The pool is sized for the whole window, but only the positions the
        // live state covered were ever written. Zeroing the rest is a memset of
        // the full window, which costs seconds once the window is 32k.
        let covered = self.stepped.len().next_multiple_of(32);
        let row = N_KV * HEAD_DIM;
        let gpu = covered.min(self.kv_gpu);
        let kv_n = gpu * row;
        let layers: Vec<usize> = self.kv_cache.keys().copied().collect();
        if kv_n > 0 {
            for il in layers {
                let (k, v) = self.kv_cache.remove(&il).expect("kv layer");
                self.kv_cache
                    .insert(il, (backend::zero(k, kv_n), backend::zero(v, kv_n)));
            }
        }
        let host = covered.saturating_sub(self.kv_gpu) * row;
        for (k, v) in self.kv_host.values_mut() {
            let host = host.min(k.len()).min(v.len());
            k[..host].fill(0.0);
            v[..host].fill(0.0);
        }
        let gdn_n = N_V_HEADS * GDN_DIM * GDN_DIM;
        let linear: Vec<usize> = self.gdn_state.keys().copied().collect();
        for il in linear {
            let s = self.gdn_state.remove(&il).expect("gdn state");
            self.gdn_state.insert(il, backend::zero(s, gdn_n));
        }
        let conv_n = 4 * CONV_CHANNELS;
        let rings: Vec<usize> = self.conv_ring.keys().copied().collect();
        for il in rings {
            let r = self.conv_ring.remove(&il).expect("conv ring");
            self.conv_ring.insert(il, backend::zero(r, conv_n));
        }
        self.kv_ops = 0;
        self.sampler_calls = 0;
        self.stepped.clear();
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
        tracing::debug!(tokens = n, "prefix cache hit");
        self.stepped.set(&ids[..n]);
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

    /// Snapshot at an exact length; the file records the tokens it covers.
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
            cache.store_exact(ids, &capture);
        }
    }

    fn capture_prefix(&self, n_tokens: usize) -> Result<crate::prefix::Capture, String> {
        let row = N_KV * HEAD_DIM;
        let gpu = n_tokens.min(self.kv_gpu);
        let mut kv_layers: Vec<usize> = self.kv_cache.keys().copied().collect();
        kv_layers.sort();
        let mut kv_k = Vec::with_capacity(kv_layers.len());
        let mut kv_v = Vec::with_capacity(kv_layers.len());
        for il in kv_layers {
            let (k, v) = &self.kv_cache[&il];
            // The snapshot is the whole prefix, whichever tier holds it, and
            // the read goes through a view: the tensor is sized for the window,
            // so a plain readback would copy the window per layer.
            let mut kk = backend::read_f32_at(k, 0, gpu * row)?;
            let mut vv = backend::read_f32_at(v, 0, gpu * row)?;
            if n_tokens > gpu {
                let (hk, hv) = &self.kv_host[&il];
                let host = (n_tokens - gpu) * row;
                kk.extend_from_slice(&hk[..host]);
                vv.extend_from_slice(&hv[..host]);
            }
            kv_k.push((il, kk));
            kv_v.push((il, vv));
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
            idx_k: Vec::new(),
            idx_pos: Vec::new(),
            ple: Vec::new(),
            token: self.read_tok(),
        })
    }

    fn write_snapshot(&mut self, snap: &crate::prefix::Snapshot) -> Result<(), String> {
        // `reset_state` only queued the clears. Finish them before the copy, or
        // a clear can land on top of the restored prefix.
        let _ = backend::read_u32(&self.tok_out, 1);
        let expect = snap.n_tokens as usize * N_KV * HEAD_DIM;
        let mut kv_layers: Vec<usize> = self.kv_cache.keys().copied().collect();
        kv_layers.sort();
        for il in kv_layers {
            let k = snap.kv_k(il)?;
            let v = snap.kv_v(il)?;
            if k.len() != expect || v.len() != expect {
                return Err(format!("kv layer {il} length"));
            }
            let (kh, vh) = self.kv_cache.remove(&il).expect("kv layer");
            let row = N_KV * HEAD_DIM;
            let gpu = k.len().min(self.kv_gpu * row);
            self.kv_cache.insert(
                il,
                (
                    backend::write_f32(kh, &k[..gpu]),
                    backend::write_f32(vh, &v[..gpu]),
                ),
            );
            // The snapshot holds the whole prefix. Rows past the device tier
            // have to go to the host, or the next token would see a hole.
            if let Some((hk, hv)) = self.kv_host.get_mut(&il) {
                let rest = k.len() - gpu;
                hk[..rest].copy_from_slice(&k[gpu..]);
                hv[..rest].copy_from_slice(&v[gpu..]);
            }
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
            let sh = self.gdn_state.remove(&il).expect("gdn state");
            let rh = self.conv_ring.remove(&il).expect("conv ring");
            self.gdn_state.insert(il, backend::write_f32(sh, &state));
            self.conv_ring.insert(il, backend::write_f32(rh, &ring));
        }
        let tok = snap.token()?;
        self.tok_out = backend::write_u32(self.tok_out.clone(), &[tok]);
        Ok(())
    }

    fn read_f32(&self, buf: &Buf, n: usize) -> Result<Vec<f32>, String> {
        backend::read_f32(buf, n)
    }

    pub fn set_ids(&mut self, ids: &[u32]) {
        let mut padded = ids.to_vec();
        padded.resize(self.ctx, 0);
        self.ids = backend::write_u32(self.ids.clone(), &padded);
    }

    pub fn device(&self) -> &burn::tensor::Device {
        &self.device
    }

    pub fn forward_for_test(&mut self, pos: usize) -> Result<(), String> {
        self.forward(pos)
    }

    fn forward(&mut self, pos: usize) -> Result<(), String> {
        let n = pos + 1;

        self.embed_at(pos)?;
        self.hidden = self.unfold_rows(self.hidden.clone(), 1, self.n_embd)?;

        for il in 0..N_LAYER {
            let layer_span = tracing::trace_span!("layer", il);
            let _lg = layer_span.enter();
            let recurrent = (il + 1) % FULL_ATTN_INTERVAL != 0;
            let attn_norm = format!("blk.{il}.attn_norm.weight");
            let post_norm = format!("blk.{il}.post_attention_norm.weight");
            let pre_span = tracing::trace_span!("pre_mixer").entered();
            let w = self.weight(&attn_norm)?.handle.clone();
            self.norm = backend::rms_norm_heads(
                self.hidden.clone(),
                w,
                self.norm.clone(),
                1,
                self.n_embd,
                self.n_embd,
                EPS,
            );
            drop(pre_span);

            if recurrent {
                let s = tracing::trace_span!("delta_net").entered();
                self.delta_net_layer(il, pos, n)?;
                drop(s);
            } else {
                let s = tracing::trace_span!("full_attn").entered();
                let qname = format!("blk.{il}.attn_q.weight");
                if self.wants_fold(&qname) {
                    self.norm = self.fold_rows(self.norm.clone(), 1, self.n_embd)?;
                }
                {
                    let x = self.norm.clone();
                    self.quantize_act(x, self.n_embd);
                }
                self.full_attn_layer(il, pos)?;
                drop(s);
            }
            let add_span = tracing::trace_span!("attn_add").entered();
            self.hidden =
                backend::add_inplace(self.hidden.clone(), self.proj_out.clone(), self.n_embd);
            drop(add_span);

            let ffn_span = tracing::trace_span!("ffn").entered();
            let w = self.weight(&post_norm)?.handle.clone();
            self.norm = backend::rms_norm_heads(
                self.hidden.clone(),
                w,
                self.norm.clone(),
                1,
                self.n_embd,
                self.n_embd,
                EPS,
            );
            let gate = format!("blk.{il}.ffn_gate.weight");
            if self.wants_fold(&gate) {
                self.norm = self.fold_rows(self.norm.clone(), 1, self.n_embd)?;
            }
            {
                let x = self.norm.clone();
                self.quantize_act(x, self.n_embd);
            }
            let gu_span = tracing::trace_span!("ffn_gate_up").entered();
            self.gate = self.matvec(&gate, self.gate.clone())?;
            self.up = self.matvec(&format!("blk.{il}.ffn_up.weight"), self.up.clone())?;
            drop(gu_span);
            let sw_span = tracing::trace_span!("ffn_swiglu").entered();
            self.mid = backend::swiglu_into(
                self.gate.clone(),
                self.up.clone(),
                self.mid.clone(),
                self.n_ff,
            );
            drop(sw_span);
            let down = format!("blk.{il}.ffn_down.weight");
            if self.wants_fold(&down) {
                self.mid = self.fold_rows(self.mid.clone(), 1, self.n_ff)?;
            }
            {
                let x = self.mid.clone();
                self.quantize_act(x, self.n_ff);
            }
            let down_span = tracing::trace_span!("ffn_down").entered();
            self.proj_out = self.matvec(&down, self.proj_out.clone())?;
            self.hidden =
                backend::add_inplace(self.hidden.clone(), self.proj_out.clone(), self.n_embd);
            drop(down_span);
            drop(ffn_span);
        }

        let head_span = tracing::trace_span!("head").entered();
        self.output_head()?;
        drop(head_span);
        Ok(())
    }

    fn output_head(&mut self) -> Result<(), String> {
        let w = self.weight("output_norm.weight")?.handle.clone();
        self.norm = backend::rms_norm_heads(
            self.hidden.clone(),
            w,
            self.norm.clone(),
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
            self.norm = self.fold_rows(self.norm.clone(), 1, self.n_embd)?;
        }
        {
            let x = self.norm.clone();
            self.quantize_act(x, self.n_embd);
        }
        let (kind, weight, out_dim, in_dim) = {
            let head = self.weight(&head_name)?;
            (
                head.format.kind,
                head.handle.clone(),
                head.out_dim,
                head.in_dim,
            )
        };
        self.logits = backend::matvec(
            kind,
            weight,
            self.qact.clone(),
            self.qact_scale.clone(),
            self.logits.clone(),
            out_dim,
            in_dim,
        );
        self.tok_out = backend::argmax(
            self.logits.clone(),
            self.argmax_vals.clone(),
            self.argmax_idxs.clone(),
            self.tok_out.clone(),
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
        &mut self,
        name: &str,
        act: Buf,
        mut q: Buf,
        mut qs: Buf,
        mut out: Buf,
        count: usize,
    ) -> Result<(Buf, Buf, Buf), String> {
        let (fmt, handle, out_dim, in_dim) = {
            let w = self.weight(name)?;
            (w.format, w.handle.clone(), w.out_dim, w.in_dim)
        };
        let kind = fmt.kind;
        match fmt {
            QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K
                if Ops::prefill_gemm_covers(out_dim, in_dim, count) =>
            {
                out = backend::kq_fma(kind, handle, act, out, out_dim, in_dim, count);
            }
            QuantFormat::Q2_0 | QuantFormat::PQ2_0
                if count >= Q2_TILE_MIN && Ops::prefill_gemm_covers(out_dim, in_dim, count) =>
            {
                let n = count * in_dim;
                (q, qs) = backend::quantize_q8(act, q, qs, n);
                self.bqact = backend::dequant_q8(q.clone(), qs.clone(), self.bqact.clone(), n);
                out = backend::kq_fma(
                    kind,
                    handle,
                    self.bqact.clone(),
                    out,
                    out_dim,
                    in_dim,
                    count,
                );
            }
            QuantFormat::Q4_K
            | QuantFormat::Q5_K
            | QuantFormat::Q6_K
            | QuantFormat::Q8_0
            | QuantFormat::Q4_0
            | QuantFormat::Q2_0
            | QuantFormat::PQ2_0 => {
                (q, qs) = backend::quantize_q8(act, q, qs, count * in_dim);
                out = backend::matmul(
                    kind,
                    handle,
                    q.clone(),
                    qs.clone(),
                    out,
                    out_dim,
                    in_dim,
                    count,
                );
            }
            QuantFormat::F32 => {
                for t in 0..count {
                    self.mid =
                        backend::copy_f32(act.clone(), t * in_dim, self.mid.clone(), 0, in_dim);
                    self.gate = backend::matvec(
                        kind,
                        handle.clone(),
                        self.mid.clone(),
                        self.qact_scale.clone(),
                        self.gate.clone(),
                        out_dim,
                        in_dim,
                    );
                    out = backend::copy_f32(self.gate.clone(), 0, out, t * out_dim, out_dim);
                }
            }
            other => {
                return Err(format!("{name}: no prefill matmul for {}", other.name));
            }
        }
        Ok((q, qs, out))
    }

    /// Layer-major prefill of `count` tokens starting at `start`. Projections
    /// are one matmul per tensor; the recurrent and attention state still
    /// advances one token at a time. Logits are written for the last token
    /// only — earlier positions are not sampled.
    fn forward_chunk(
        &mut self,
        start: usize,
        count: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<bool, String> {
        if count == 0 || count > PREFILL_CHUNK {
            return Err(format!("prefill chunk {count} outside 1..={PREFILL_CHUNK}"));
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(false);
        }
        let mut bh = self.bh.clone();
        let mut bn = self.bn.clone();
        let mut bq = self.bq.clone();
        let mut bqs = self.bqs.clone();
        let mut bproj = self.bproj.clone();
        let sp_embed = tracing::trace_span!("qwen_embed").entered();
        bh = self.embed_batch_into(start, count, bh)?;
        // One butterfly for the chunk. A launch per token was dispatch, not math.
        bh = self.unfold_rows(bh, count, self.n_embd)?;
        drop(sp_embed);

        for il in 0..N_LAYER {
            if crate::arch::cancel_requested(cancel) {
                return Ok(false);
            }
            let recurrent = (il + 1) % FULL_ATTN_INTERVAL != 0;
            let attn_norm = self
                .weight(&format!("blk.{il}.attn_norm.weight"))?
                .handle
                .clone();
            bn = backend::rms_norm_heads(
                bh.clone(),
                attn_norm,
                bn,
                count,
                self.n_embd,
                self.n_embd,
                EPS,
            );
            self.bh = bh.clone();
            self.bn = bn.clone();
            self.bq = bq.clone();
            self.bqs = bqs.clone();
            self.bproj = bproj.clone();
            let sp_mix = tracing::trace_span!("qwen_mixer").entered();
            if recurrent {
                self.prefill_delta(il, start, count)?;
            } else {
                if self.wants_fold(&format!("blk.{il}.attn_q.weight")) {
                    self.bn = self.fold_rows(self.bn.clone(), count, self.n_embd)?;
                }
                self.prefill_attn(il, start, count)?;
            }
            bh = self.bh.clone();
            bn = self.bn.clone();
            bq = self.bq.clone();
            bqs = self.bqs.clone();
            bproj = self.bproj.clone();
            bh = backend::add_inplace(bh, bproj.clone(), count * self.n_embd);
            drop(sp_mix);

            let post = self
                .weight(&format!("blk.{il}.post_attention_norm.weight"))?
                .handle
                .clone();
            bn =
                backend::rms_norm_heads(bh.clone(), post, bn, count, self.n_embd, self.n_embd, EPS);
            if self.wants_fold(&format!("blk.{il}.ffn_gate.weight")) {
                bn = self.fold_rows(bn.clone(), count, self.n_embd)?;
            }
            let sp_ffn = tracing::trace_span!("qwen_ffn").entered();
            let mut bo = self.bo.clone();
            let mut bo2 = self.bo2.clone();
            let mut bmid = self.bmid.clone();
            {
                let (q_out, qs_out, o_out) = self.project(
                    &format!("blk.{il}.ffn_gate.weight"),
                    bn.clone(),
                    bq,
                    bqs,
                    bo,
                    count,
                )?;
                bq = q_out;
                bqs = qs_out;
                bo = o_out;
            }
            {
                let (q_out, qs_out, o_out) = self.project(
                    &format!("blk.{il}.ffn_up.weight"),
                    bn.clone(),
                    bq,
                    bqs,
                    bo2,
                    count,
                )?;
                bq = q_out;
                bqs = qs_out;
                bo2 = o_out;
            }
            bmid = backend::swiglu_into(bo.clone(), bo2.clone(), bmid, count * self.n_ff);
            if self.wants_fold(&format!("blk.{il}.ffn_down.weight")) {
                bmid = self.fold_rows(bmid.clone(), count, self.n_ff)?;
            }
            {
                let (q_out, qs_out, o_out) = self.project(
                    &format!("blk.{il}.ffn_down.weight"),
                    bmid.clone(),
                    bq,
                    bqs,
                    bproj,
                    count,
                )?;
                bq = q_out;
                bqs = qs_out;
                bproj = o_out;
            }
            bh = backend::add_inplace(bh, bproj.clone(), count * self.n_embd);
            self.bo = bo;
            self.bo2 = bo2;
            self.bmid = bmid;
            drop(sp_ffn);
        }
        if crate::arch::cancel_requested(cancel) {
            return Ok(false);
        }
        self.hidden = backend::copy_f32(
            bh,
            (count - 1) * self.n_embd,
            self.hidden.clone(),
            0,
            self.n_embd,
        );
        let sp_head = tracing::trace_span!("qwen_head").entered();
        self.output_head()?;
        drop(sp_head);
        Ok(true)
    }

    fn prefill_delta(&mut self, il: usize, start: usize, count: usize) -> Result<(), String> {
        let bn = self.bn.clone();
        let mut bq = self.bq.clone();
        let mut bqs = self.bqs.clone();
        let mut bqkv = self.bqkv.clone();
        let mut bz = self.bz.clone();
        let mut bbeta = self.bbeta.clone();
        let mut balpha = self.balpha.clone();
        let mut bmid = self.bmid.clone();
        let mut bproj = self.bproj.clone();
        let qkv = format!("blk.{il}.attn_qkv.weight");
        let mixer = if self.wants_fold(&qkv) {
            // beta and alpha stay on the untransformed residual. The folded
            // copy is only the input of qkv and the gate.
            bproj = backend::copy_f32(bn.clone(), 0, bproj, 0, count * self.n_embd);
            bproj = self.fold_rows(bproj, count, self.n_embd)?;
            bproj.clone()
        } else {
            bn.clone()
        };
        {
            let (q_out, qs_out, o_out) = self.project(&qkv, mixer.clone(), bq, bqs, bqkv, count)?;
            bq = q_out;
            bqs = qs_out;
            bqkv = o_out;
        }
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.attn_gate.weight"),
                mixer.clone(),
                bq,
                bqs,
                bz,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            bz = o_out;
        }
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.ssm_beta.weight"),
                bn.clone(),
                bq,
                bqs,
                bbeta,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            bbeta = o_out;
        }
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.ssm_alpha.weight"),
                bn.clone(),
                bq,
                bqs,
                balpha,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            balpha = o_out;
        }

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
        let (st, chunk_out, ring) = backend::gdn_chunk(
            bqkv.clone(),
            bz.clone(),
            bbeta.clone(),
            balpha.clone(),
            ring,
            wconv,
            dt,
            a,
            st,
            norm_w,
            bmid,
            start,
            count,
            CONV_CHANNELS,
            KEY_DIM,
            N_V_HEADS,
            EPS,
            qscale,
            0,
        );
        bmid = chunk_out;
        self.gdn_state.insert(il, st);
        self.conv_ring.insert(il, ring);
        let ssm = format!("blk.{il}.ssm_out.weight");
        let gdn = self.hadamard.as_ref().and_then(|h| h.gdn);
        let ssm_in = if let Some((hd, nk, rep)) = gdn {
            bz = backend::gdn_regroup(bmid.clone(), bz, count, hd, nk, rep);
            bz = self.fold_rows(bz, count, VALUE_DIM)?;
            bz.clone()
        } else {
            if self.wants_fold(&ssm) {
                bmid = self.fold_rows(bmid, count, VALUE_DIM)?;
            }
            bmid.clone()
        };
        {
            let (q_out, qs_out, o_out) = self.project(&ssm, ssm_in, bq, bqs, bproj, count)?;
            bq = q_out;
            bqs = qs_out;
            bproj = o_out;
        }
        self.bq = bq;
        self.bqs = bqs;
        self.bqkv = bqkv;
        self.bz = bz;
        self.bbeta = bbeta;
        self.balpha = balpha;
        self.bmid = bmid;
        self.bproj = bproj;
        Ok(())
    }

    fn prefill_attn(&mut self, il: usize, start: usize, count: usize) -> Result<(), String> {
        let bn = self.bn.clone();
        let mut bq = self.bq.clone();
        let mut bqs = self.bqs.clone();
        let mut bqkv = self.bqkv.clone();
        let mut bk = self.bk.clone();
        let mut bv = self.bv.clone();
        let mut bz = self.bz.clone();
        let mut bproj = self.bproj.clone();
        let q_dim = N_HEADS * HEAD_DIM * 2;
        let kv_dim = N_KV * HEAD_DIM;
        let attn_dim = N_HEADS * HEAD_DIM;
        let sp_qkv = tracing::trace_span!("qwen_attn_qkv").entered();
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.attn_q.weight"),
                bn.clone(),
                bq,
                bqs,
                bqkv,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            bqkv = o_out;
        }
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.attn_k.weight"),
                bn.clone(),
                bq,
                bqs,
                bk,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            bk = o_out;
        }
        {
            let (q_out, qs_out, o_out) = self.project(
                &format!("blk.{il}.attn_v.weight"),
                bn.clone(),
                bq,
                bqs,
                bv,
                count,
            )?;
            bq = q_out;
            bqs = qs_out;
            bv = o_out;
        }
        drop(sp_qkv);
        let sp_prep = tracing::trace_span!("qwen_attn_prep").entered();
        let qn = self
            .weight(&format!("blk.{il}.attn_q_norm.weight"))?
            .handle
            .clone();
        let kn = self
            .weight(&format!("blk.{il}.attn_k_norm.weight"))?
            .handle
            .clone();
        let (mut kcache, mut vcache) = self
            .kv_cache
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        self.bqnorm = backend::rms_norm_heads_batch(
            bqkv.clone(),
            qn,
            self.bqnorm.clone(),
            count,
            N_HEADS,
            HEAD_DIM,
            HEAD_DIM * 2,
            q_dim,
            EPS,
        );
        self.bqnorm = backend::rope_apply_batch(
            self.bqnorm.clone(),
            N_HEADS,
            HEAD_DIM,
            ROPE_DIM,
            start,
            count,
            ROPE_BASE,
        );
        self.bkn = backend::rms_norm_heads_batch(
            bk.clone(),
            kn,
            self.bkn.clone(),
            count,
            N_KV,
            HEAD_DIM,
            HEAD_DIM,
            kv_dim,
            EPS,
        );
        self.bkn = backend::rope_apply_batch(
            self.bkn.clone(),
            N_KV,
            HEAD_DIM,
            ROPE_DIM,
            start,
            count,
            ROPE_BASE,
        );
        let row = kv_dim;
        if start < self.kv_gpu {
            let gcount = count.min(self.kv_gpu - start);
            (kcache, vcache) = backend::kv_store_chunk(
                self.bkn.clone(),
                bv.clone(),
                kcache,
                vcache,
                start,
                row,
                gcount,
                self.kv_gpu,
            );
        }
        if start + count > self.kv_gpu {
            let hstart = self.kv_gpu.saturating_sub(start);
            let hcount = count - hstart;
            let k_data = backend::read_f32(&self.bkn, count * row)?;
            let v_data = backend::read_f32(&bv, count * row)?;
            let (hk, hv) = self
                .kv_host
                .get_mut(&il)
                .ok_or_else(|| format!("missing host kv for layer {il}"))?;
            let at = (start + hstart - self.kv_gpu) * row;
            hk[at..at + hcount * row]
                .copy_from_slice(&k_data[hstart * row..hstart * row + hcount * row]);
            hv[at..at + hcount * row]
                .copy_from_slice(&v_data[hstart * row..hstart * row + hcount * row]);
        }
        self.kv_ops += count as u64;
        self.kv_cache.insert(il, (kcache.clone(), vcache.clone()));
        drop(sp_prep);
        let seq_len = start + count;
        let gpu_rows = seq_len.min(self.kv_gpu);
        let host_rows = seq_len - gpu_rows;
        let sp_stage = tracing::trace_span!("qwen_attn_stage").entered();
        let (staged_k, staged_v) = if host_rows > 0 {
            let hk_gpu = self
                .host_k
                .clone()
                .ok_or("host kv staging buffer missing")?;
            let hv_gpu = self
                .host_v
                .clone()
                .ok_or("host kv staging buffer missing")?;
            let (hk, hv) = self
                .kv_host
                .get(&il)
                .ok_or_else(|| format!("missing host kv for layer {il}"))?;
            let hk_gpu = backend::write_f32_at(hk_gpu, 0, &hk[..host_rows * row]);
            let hv_gpu = backend::write_f32_at(hv_gpu, 0, &hv[..host_rows * row]);
            (hk_gpu, hv_gpu)
        } else {
            (kcache.clone(), vcache.clone())
        };
        drop(sp_stage);
        let sp_kernel = tracing::trace_span!("qwen_attn_kernel").entered();
        self.battn = backend::attn_flash_prefill(
            self.bqnorm.clone(),
            kcache,
            vcache,
            staged_k,
            staged_v,
            self.battn.clone(),
            N_HEADS,
            N_KV,
            gpu_rows,
            seq_len,
            count,
            scale,
        )?;
        drop(sp_kernel);
        let sp_out = tracing::trace_span!("qwen_attn_out").entered();
        bz = backend::attn_gate_batch(
            self.battn.clone(),
            bqkv.clone(),
            bz,
            count,
            N_HEADS,
            HEAD_DIM,
        );
        let out_name = format!("blk.{il}.attn_output.weight");
        if self.wants_fold(&out_name) {
            bz = self.fold_rows(bz.clone(), count, attn_dim)?;
        }
        {
            let (q_out, qs_out, o_out) =
                self.project(&out_name, bz.clone(), bq, bqs, bproj, count)?;
            bq = q_out;
            bqs = qs_out;
            bproj = o_out;
        }
        self.bq = bq;
        self.bqs = bqs;
        self.bqkv = bqkv;
        self.bk = bk;
        self.bv = bv;
        self.bz = bz;
        self.bproj = bproj;
        drop(sp_out);
        Ok(())
    }

    fn full_attn_layer(&mut self, il: usize, pos: usize) -> Result<(), String> {
        self.qfull = self.matvec(&format!("blk.{il}.attn_q.weight"), self.qfull.clone())?;
        self.kraw = self.matvec(&format!("blk.{il}.attn_k.weight"), self.kraw.clone())?;
        self.vattn = self.matvec(&format!("blk.{il}.attn_v.weight"), self.vattn.clone())?;

        let qn = self
            .weight(&format!("blk.{il}.attn_q_norm.weight"))?
            .handle
            .clone();
        let kn = self
            .weight(&format!("blk.{il}.attn_k_norm.weight"))?
            .handle
            .clone();
        self.qnorm = backend::rms_norm_heads(
            self.qfull.clone(),
            qn,
            self.qnorm.clone(),
            N_HEADS,
            HEAD_DIM,
            HEAD_DIM * 2,
            EPS,
        );
        self.knorm = backend::rms_norm_heads(
            self.kraw.clone(),
            kn,
            self.knorm.clone(),
            N_KV,
            HEAD_DIM,
            HEAD_DIM,
            EPS,
        );
        self.qnorm = backend::rope_apply(
            self.qnorm.clone(),
            N_HEADS,
            HEAD_DIM,
            ROPE_DIM,
            pos,
            ROPE_BASE,
        );
        self.knorm =
            backend::rope_apply(self.knorm.clone(), N_KV, HEAD_DIM, ROPE_DIM, pos, ROPE_BASE);

        let (kcache, vcache) = self
            .kv_cache
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing kv cache for layer {il}"))?;
        let (kcache, vcache) = self.store_kv(il, kcache, vcache, pos)?;
        self.kv_cache.insert(il, (kcache.clone(), vcache.clone()));
        self.kv_ops += 1;

        // Long-context decode goes through the cubek launch, which wins from
        // 128 positions up. Below that the handrolled trio is faster. Both
        // paths compute causal softmax(q k^T) v; the Q-gate is applied below
        // in either case. Past the device tier the two partials are merged.
        self.attn_raw = self.attend(il, kcache, vcache, pos)?;
        self.attn_gated = backend::attn_gate(
            self.attn_raw.clone(),
            self.qfull.clone(),
            self.attn_gated.clone(),
            N_HEADS,
            HEAD_DIM,
        );
        // Same fold the chunk applies: this projection is on the Hadamard
        // list, and skipping it is what made layer 3 disagree with prefill.
        let out_name = format!("blk.{il}.attn_output.weight");
        let attn_dim = N_HEADS * HEAD_DIM;
        if self.wants_fold(&out_name) {
            self.attn_gated = self.fold_rows(self.attn_gated.clone(), 1, attn_dim)?;
        }
        {
            let x = self.attn_gated.clone();
            self.quantize_act(x, attn_dim);
        }
        self.proj_out = self.matvec(&out_name, self.proj_out.clone())?;
        Ok(())
    }

    /// Write the current K and V row. Inside the device tier that is the
    /// cache write it always was; past it the row goes to host RAM instead,
    /// which is then the only copy attention reads for those positions.
    fn store_kv(
        &mut self,
        il: usize,
        kcache: Buf,
        vcache: Buf,
        pos: usize,
    ) -> Result<(Buf, Buf), String> {
        let row = N_KV * HEAD_DIM;
        if pos >= self.kv_gpu {
            let krow = self.read_f32(&self.knorm, row)?;
            let vrow = self.read_f32(&self.vattn, row)?;
            let (hk, hv) = self.kv_host.get_mut(&il).expect("host kv layer");
            let at = (pos - self.kv_gpu) * row;
            hk[at..at + row].copy_from_slice(&krow);
            hv[at..at + row].copy_from_slice(&vrow);
            return Ok((kcache, vcache));
        }
        Ok(backend::kv_store(
            self.knorm.clone(),
            self.vattn.clone(),
            kcache,
            vcache,
            pos,
            N_KV,
            HEAD_DIM,
            self.kv_gpu,
        ))
    }

    /// `softmax(q k^T) v` over positions `0..=pos`. Inside the device tier this
    /// is the kernel path unchanged. Past it the device partial covers only
    /// `[0, kv_gpu)` and the rest is a host dot product; the two combine by
    /// log-sum-exp, which is the same softmax over the joined window.
    fn attend(&mut self, il: usize, kcache: Buf, vcache: Buf, pos: usize) -> Result<Buf, String> {
        let n = pos + 1;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        if n <= self.kv_gpu {
            return Ok(if n >= CUBEK_DECODE_MIN {
                backend::attn_cubek(
                    self.qnorm.clone(),
                    kcache,
                    vcache,
                    self.attn_raw.clone(),
                    N_HEADS,
                    N_KV,
                    HEAD_DIM,
                    n,
                    scale,
                )?
            } else {
                self.scores = backend::attn_scores(
                    self.qnorm.clone(),
                    kcache,
                    self.scores.clone(),
                    N_HEADS,
                    N_KV,
                    HEAD_DIM,
                    n,
                    self.ctx,
                    scale,
                    0,
                );
                self.scores = backend::attn_softmax(self.scores.clone(), N_HEADS, n, self.ctx, 0);
                backend::attn_output(
                    self.scores.clone(),
                    vcache,
                    self.attn_raw.clone(),
                    N_HEADS,
                    N_KV,
                    HEAD_DIM,
                    n,
                    self.ctx,
                    0,
                )
            });
        }

        // The device partial stops where the host tier starts, so its softmax
        // never touches a row that only the host copy is authoritative for.
        self.scores = backend::attn_scores(
            self.qnorm.clone(),
            kcache,
            self.scores.clone(),
            N_HEADS,
            N_KV,
            HEAD_DIM,
            self.kv_gpu,
            self.ctx,
            scale,
            0,
        );
        // The whole window comes back because the device rows are `ctx`-strided;
        // only the first `kv_gpu` of each head hold the partial. Unreachable
        // unless `--kv-gpu-ctx` spills KV to host, and then the readback is the
        // price of merging two tiers, not something the read size can fix.
        let scores = self.read_f32(&self.scores, N_HEADS * self.ctx)?;
        self.scores = backend::attn_softmax(self.scores.clone(), N_HEADS, self.kv_gpu, self.ctx, 0);
        self.attn_raw = backend::attn_output(
            self.scores.clone(),
            vcache,
            self.attn_raw.clone(),
            N_HEADS,
            N_KV,
            HEAD_DIM,
            self.kv_gpu,
            self.ctx,
            0,
        );
        let out_gpu = self.read_f32(&self.attn_raw, N_HEADS * HEAD_DIM)?;
        let q = self.read_f32(&self.qnorm, N_HEADS * HEAD_DIM)?;
        let (hk, hv) = &self.kv_host[&il];
        let host_rows = pos - self.kv_gpu + 1;
        let row = N_KV * HEAD_DIM;
        let merged = merge_attention(
            &q,
            &scores,
            &out_gpu,
            &hk[..host_rows * row],
            &hv[..host_rows * row],
            self.kv_gpu,
            host_rows,
            self.ctx,
            scale,
        );
        Ok(backend::write_f32(self.attn_raw.clone(), &merged))
    }

    fn embed_at(&mut self, idx: usize) -> Result<(), String> {
        let (format, handle, words) = {
            let emb = self.weight("token_embd.weight")?;
            (emb.format, emb.handle.clone(), emb.bytes.div_ceil(4))
        };
        self.hidden = match format {
            QuantFormat::Q6_K => backend::embed_q6k(
                self.ids.clone(),
                self.ctx,
                idx,
                handle,
                words,
                self.hidden.clone(),
                self.n_embd,
            ),
            QuantFormat::Q2_0 | QuantFormat::PQ2_0 => backend::embed_q2(
                format.kind,
                self.ids.clone(),
                self.ctx,
                idx,
                handle,
                words,
                self.hidden.clone(),
                self.n_embd,
            ),
            other => {
                return Err(format!(
                    "token_embd.weight: no embedding kernel for {}",
                    other.name
                ));
            }
        };
        Ok(())
    }

    fn embed_batch_into(
        &self,
        start: usize,
        count: usize,
        out: backend::Tensor<1>,
    ) -> Result<backend::Tensor<1>, String> {
        let (format, handle, words) = {
            let emb = self.weight("token_embd.weight")?;
            (emb.format, emb.handle.clone(), emb.bytes.div_ceil(4))
        };
        match format {
            QuantFormat::Q6_K => Ok(backend::embed_q6k_batch(
                self.ids.clone(),
                self.ctx,
                start,
                handle,
                words,
                out,
                self.n_embd,
                count,
            )),
            QuantFormat::Q2_0 | QuantFormat::PQ2_0 => Ok(backend::embed_q2_batch(
                format.kind,
                self.ids.clone(),
                self.ctx,
                start,
                handle,
                words,
                out,
                self.n_embd,
                count,
            )),
            other => Err(format!(
                "token_embd.weight: no embedding kernel for {}",
                other.name
            )),
        }
    }

    fn delta_net_layer(&mut self, il: usize, pos: usize, _n: usize) -> Result<(), String> {
        let qkv = format!("blk.{il}.attn_qkv.weight");
        if self.wants_fold(&qkv) {
            self.mid = backend::copy_f32(self.norm.clone(), 0, self.mid.clone(), 0, self.n_embd);
            self.mid = self.fold_rows(self.mid.clone(), 1, self.n_embd)?;
            {
                let x = self.mid.clone();
                self.quantize_act(x, self.n_embd);
            }
        } else {
            {
                let x = self.norm.clone();
                self.quantize_act(x, self.n_embd);
            }
        }
        self.qkv = self.matvec(&qkv, self.qkv.clone())?;
        self.z = self.matvec(&format!("blk.{il}.attn_gate.weight"), self.z.clone())?;
        // beta and alpha are f32, and they read the untransformed residual.
        // `matvec` would hand them the quantized qkv activation.
        let norm = self.norm.clone();
        self.beta_in = self.matvec_act(
            &format!("blk.{il}.ssm_beta.weight"),
            norm.clone(),
            self.beta_in.clone(),
        )?;
        self.alpha_in = self.matvec_act(
            &format!("blk.{il}.ssm_alpha.weight"),
            norm,
            self.alpha_in.clone(),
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
        let (conv_q, conv_k, conv_v, ring) = backend::conv1d_silu(
            self.qkv.clone(),
            ring,
            wconv,
            self.conv_q.clone(),
            self.conv_k.clone(),
            self.conv_v.clone(),
            pos,
            CONV_CHANNELS,
            KEY_DIM,
        );
        self.conv_q = conv_q;
        self.conv_k = conv_k;
        self.conv_v = conv_v;
        self.conv_ring.insert(il, ring);

        let qscale = 1.0f32 / (GDN_DIM as f32).sqrt();
        self.gdn_q = backend::l2norm_heads(
            self.conv_q.clone(),
            self.gdn_q.clone(),
            N_K_HEADS,
            GDN_DIM,
            EPS,
            qscale,
        );
        self.gdn_k = backend::l2norm_heads(
            self.conv_k.clone(),
            self.gdn_k.clone(),
            N_K_HEADS,
            GDN_DIM,
            EPS,
            1.0,
        );

        let dt = self
            .weight(&format!("blk.{il}.ssm_dt.bias"))?
            .handle
            .clone();
        let a = self.weight(&format!("blk.{il}.ssm_a"))?.handle.clone();
        let (decay, beta) = backend::gdn_gates(
            self.beta_in.clone(),
            self.alpha_in.clone(),
            dt,
            a,
            self.decay.clone(),
            self.beta.clone(),
            N_V_HEADS,
        );
        self.decay = decay;
        self.beta = beta;

        let st = self
            .gdn_state
            .get(&il)
            .cloned()
            .ok_or_else(|| format!("missing state for layer {il}"))?;
        let (st, gdn_y) = backend::gdn_step(
            self.gdn_q.clone(),
            self.gdn_k.clone(),
            self.conv_v.clone(),
            st,
            self.gdn_y.clone(),
            self.decay.clone(),
            self.beta.clone(),
            N_V_HEADS,
            N_K_HEADS,
            GDN_DIM,
        );
        self.gdn_state.insert(il, st);
        self.gdn_y = gdn_y;
        let norm_w = self
            .weight(&format!("blk.{il}.ssm_norm.weight"))?
            .handle
            .clone();
        self.gdn_norm = backend::gdn_norm(
            self.gdn_y.clone(),
            self.gdn_inv.clone(),
            norm_w,
            self.z.clone(),
            self.gdn_norm.clone(),
            N_V_HEADS,
            GDN_DIM,
            EPS,
            0,
        );
        let ssm = format!("blk.{il}.ssm_out.weight");
        let gdn = self.hadamard.as_ref().and_then(|h| h.gdn);
        if let Some((hd, nk, rep)) = gdn {
            self.mid =
                backend::gdn_regroup(self.gdn_norm.clone(), self.mid.clone(), 1, hd, nk, rep);
            self.mid = self.fold_rows(self.mid.clone(), 1, VALUE_DIM)?;
            {
                let x = self.mid.clone();
                self.quantize_act(x, VALUE_DIM);
            }
        } else {
            if self.wants_fold(&ssm) {
                self.gdn_norm = self.fold_rows(self.gdn_norm.clone(), 1, VALUE_DIM)?;
            }
            {
                let x = self.gdn_norm.clone();
                self.quantize_act(x, VALUE_DIM);
            }
        }
        self.proj_out = self.matvec(&ssm, self.proj_out.clone())?;
        Ok(())
    }

    pub fn read_tok(&self) -> u32 {
        backend::read_u32(&self.tok_out, 1)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0)
    }

    pub fn read_ids(&self) -> Vec<u32> {
        backend::read_u32(&self.ids, self.ctx).unwrap_or_default()
    }

    pub fn top_logits(&self, k: usize) -> Vec<(u32, f32)> {
        let Ok(vals) = backend::read_f32(&self.logits, self.n_vocab) else {
            return Vec::new();
        };
        let mut vals: Vec<(u32, f32)> = vals
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i as u32, v))
            .collect();
        vals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        vals.truncate(k);
        vals
    }

    /// The next token. A greedy request keeps the GPU argmax. Anything else
    /// reads the logits the matvec just wrote. A reasoning budget that has
    /// run out forces the closing think token instead of either.
    /// Picks the next token, and the raw logits it was picked from when the
    /// request asked for logprobs (empty otherwise, so a plain request keeps the
    /// device argmax and never reads the vocabulary back).
    fn pick_token(
        &mut self,
        sampler: &mut crate::Sampler,
        generated: &[Token],
        history: &[u32],
        options: &crate::GenerateOptions,
    ) -> Result<(u32, Vec<f32>), String> {
        if let Some(tok) =
            crate::sample::reasoning_force(generated, options.reasoning_budget, options.think_end)
        {
            return Ok((tok, Vec::new()));
        }
        let want_lp = options.logprobs_top > 0;
        if sampler.is_greedy() && !want_lp {
            return Ok((self.read_tok(), Vec::new()));
        }
        let mut logits = self.read_f32(&self.logits, self.n_vocab)?;
        if sampler.is_greedy() {
            return Ok((crate::sample::argmax(&logits), logits));
        }
        let raw = logits.clone();
        let tok = sampler.sample(&mut logits, history, self.eos_id);
        Ok((tok, raw))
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
        if options.is_cancelled() {
            return Ok(GenReport::cancelled(prompt_ids.len()));
        }
        self.set_ids(prompt_ids);
        let mut sampler = crate::Sampler::new(options.sample.clone());
        // A chat turn re-sends the conversation, so the new prompt usually
        // extends what is still resident and only the new message is stepped.
        // Without that, the prefix cache would restore the last 256-token grid
        // boundary and redo everything after it, every turn.
        let mut resume = self.stepped.continue_len(prompt_ids);
        if resume == 0 {
            self.reset_state();
            resume = self.restore_prefix(prompt_ids);
        }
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
        let mut progress = crate::progress::Progress::prefill(quiet, prompt_len);
        let chunk = PREFILL_CHUNK;
        let mut chunk_idx = 0usize;
        let mut prefill_cancelled = false;
        while prefilled < prompt_len {
            if options.is_cancelled() {
                prefill_cancelled = true;
                break;
            }
            let count = chunk.min(prompt_len - prefilled);
            let t0 = Instant::now();
            let span = tracing::trace_span!("prefill_chunk", chunk = chunk_idx, tokens = count);
            let _guard = span.enter();
            let completed = self.forward_chunk(prefilled, count, options.cancel.as_deref())?;
            if !completed {
                prefill_cancelled = true;
                break;
            }
            self.stepped
                .record(&prompt_ids[prefilled..prefilled + count]);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            tracing::trace!(chunk = chunk_idx, tokens = count, ms, "prefill chunk done");
            prefilled += count;
            progress.step(prefilled);
            chunk_idx += 1;
            // The device state is consistent at a chunk end. A grid boundary
            // there is the next request's resume point, including a prompt
            // that ends on the grid.
            if prefilled == prompt_len || crate::prefix::should_store(prefilled, prompt_len) {
                self.store_prefix(prompt_ids, prefilled);
                let boundary = options.cache_boundary;
                if prefilled == prompt_len && boundary > 0 && boundary < prompt_len {
                    self.store_prefix_at(prompt_ids, boundary);
                }
            }
        }
        // A request that restored the whole prompt leaves no chunk to capture,
        // so re-store the end here; otherwise the warm entry is spent by one use.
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
        let mut vram_peak_mb = vram_used_mb();

        // decode: the first generated token belongs at position prompt_len
        let mut generated: Vec<Token> = Vec::with_capacity(max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut last_tok = 0u32;
        let mut stop = crate::StopReason::MaxTokens;
        if prefill_cancelled || options.is_cancelled() {
            stop = crate::StopReason::Cancelled;
        } else {
            let (tok, raw) = self.pick_token(&mut sampler, &generated, &history, options)?;
            last_tok = tok;
            generated.push(Token::emitted(tok, &raw, options.logprobs_top));
            history.push(last_tok);
            if !on_token(last_tok) || options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
            } else if last_tok == self.eos_id {
                stop = crate::StopReason::Eos;
            }
        }
        if max_tokens > 1 && stop == crate::StopReason::MaxTokens {
            self.ids = backend::set_id(self.ids.clone(), self.ctx, prompt_len, last_tok);
        }
        let mut decode_total_ms = 0.0f64;
        let mut steps_timed = 0usize;
        let mut decode_progress = crate::progress::Progress::decode(quiet, max_tokens);

        for step in 0..max_tokens.saturating_sub(1) {
            if stop != crate::StopReason::MaxTokens {
                break;
            }
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let pos = prompt_len + step;
            let t0 = Instant::now();
            let span = tracing::trace_span!("decode_step", step);
            let _guard = span.enter();
            self.ids = backend::set_id(self.ids.clone(), self.ctx, pos, last_tok);
            let fwd_span = tracing::trace_span!("forward_launch").entered();
            self.forward(pos)?;
            drop(fwd_span);
            self.stepped.record(&[last_tok]);
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let pick_span = tracing::trace_span!("pick_token").entered();
            let (tok, raw) = self.pick_token(&mut sampler, &generated, &history, options)?;
            drop(pick_span);
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            tracing::trace!(step = step + 1, token = tok, ms, "decode step done");
            vram_peak_mb = vram_peak_mb.max(vram_used_mb());
            decode_total_ms += ms;
            steps_timed += 1;
            generated.push(Token::emitted(tok, &raw, options.logprobs_top));
            history.push(tok);
            last_tok = tok;
            decode_progress.step(generated.len());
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
        if stop == crate::StopReason::Cancelled {
            backend::sync();
            // A chunk that stopped halfway leaves the state at an unknown
            // position, so the next request has to rebuild it.
            self.stepped.clear();
        }
        vram_peak_mb = vram_peak_mb.max(vram_used_mb());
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
                sampler_calls: self.sampler_calls,
                ..Default::default()
            },
            prefix_cached: resume,
            vram_peak_mb,
            stop_reason: stop,
            ..GenReport::new(prompt_len)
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

pub use crate::{GenReport, Token};

pub fn eos_from_gguf(gguf: &GgufFile) -> u32 {
    metadata_u64(&gguf.metadata, "tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One softmax over the whole window, the thing the merge has to reproduce.
    fn full_softmax(q: &[f32], k: &[f32], v: &[f32], rows: usize, scale: f32) -> Vec<f32> {
        let group = N_HEADS / N_KV;
        let mut out = vec![0.0f32; N_HEADS * HEAD_DIM];
        for h in 0..N_HEADS {
            let kv = h / group;
            let mut scores = vec![0.0f32; rows];
            for t in 0..rows {
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += q[h * HEAD_DIM + d] * k[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
                }
                scores[t] = dot * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f32;
                for t in 0..rows {
                    acc += scores[t] / sum * v[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
                }
                out[h * HEAD_DIM + d] = acc;
            }
        }
        out
    }

    #[test]
    fn merged_partials_match_one_softmax() {
        // Small stand-in for the head geometry: the merge only cares about the
        // split, so a short prefix and a handful of host rows is enough.
        let gpu_rows = 3;
        let host_rows = 2;
        let rows = gpu_rows + host_rows;
        let ctx = 8;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let q: Vec<f32> = (0..N_HEADS * HEAD_DIM)
            .map(|i| ((i * 17) % 100) as f32 / 50.0 - 1.0)
            .collect();
        let k: Vec<f32> = (0..rows * N_KV * HEAD_DIM)
            .map(|i| ((i * 13) % 100) as f32 / 50.0 - 1.0)
            .collect();
        let v: Vec<f32> = (0..rows * N_KV * HEAD_DIM)
            .map(|i| ((i * 29) % 100) as f32 / 40.0 - 1.2)
            .collect();

        // The device partial, computed the same way the kernel does: softmax
        // over the leading rows only, scores strided by the full context.
        let mut scores = vec![0.0f32; N_HEADS * ctx];
        let mut out_gpu = vec![0.0f32; N_HEADS * HEAD_DIM];
        let group = N_HEADS / N_KV;
        for h in 0..N_HEADS {
            let kv = h / group;
            let mut row = vec![0.0f32; gpu_rows];
            for t in 0..gpu_rows {
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += q[h * HEAD_DIM + d] * k[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
                }
                row[t] = dot * scale;
                scores[h * ctx + t] = row[t];
            }
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut row {
                *s = (*s - max).exp();
                sum += *s;
            }
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f32;
                for t in 0..gpu_rows {
                    acc += row[t] / sum * v[t * N_KV * HEAD_DIM + kv * HEAD_DIM + d];
                }
                out_gpu[h * HEAD_DIM + d] = acc;
            }
        }

        let row = N_KV * HEAD_DIM;
        let merged = merge_attention(
            &q,
            &scores,
            &out_gpu,
            &k[gpu_rows * row..],
            &v[gpu_rows * row..],
            gpu_rows,
            host_rows,
            ctx,
            scale,
        );
        let expect = full_softmax(&q, &k, &v, rows, scale);
        for (got, want) in merged.iter().zip(&expect) {
            assert!(
                (got - want).abs() < 1e-4,
                "merged {got} differs from full softmax {want}"
            );
        }
    }

    #[test]
    fn kv_gpu_positions_defaults_to_the_whole_context() {
        assert_eq!(kv_gpu_positions(64, None).unwrap(), 64);
        assert_eq!(kv_gpu_positions(64, Some(32)).unwrap(), 32);

        // A cut past the context is the same as no cut.
        assert_eq!(kv_gpu_positions(64, Some(128)).unwrap(), 64);
        assert!(kv_gpu_positions(64, Some(0)).is_err());
    }
}
