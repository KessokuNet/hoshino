//! NVIDIA Dory 2.0: a looped hybrid of Gated Delta Product, attention and a squared-ReLU MLP.
//!
//! The physical stack is an input block, one recurrent block repeated
//! `num_loops` times (1..=`max_loops`), and an output block. Recurrent state
//! carries across loops; attention KV is shared across loops only in
//! `last_loop` mode. The graph matches `llama_model_dory2`
//! (shan18/llama.cpp `957aeb2`).
//!
//! `TrunkConfig::dory_loops` overrides the GGUF loop count and
//! `TrunkConfig::dory_kv` selects `last_loop` or `per_loop`; a file that omits
//! the key uses `last_loop`.

use crate::{ModelArch, Token};
use cubecl_common::bytes::Bytes;
use cubecl_runtime::client::Client;
use cubecl_runtime::runtime::Runtime as _;
use cubecl_runtime::server::Handle;
use hoshino_gguf::loader::{GgufFile, metadata_str, metadata_u64};
use hoshino_kernels::dory::DoryKernels;
use hoshino_kernels::ops::Ops;
use hoshino_num::{QuantFormat, dequant_row};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

const ARGMAX_CHUNKS: usize = 256;
/// A dequantized tensor larger than this is a weight the matvec should have kept packed.
const DEQUANT_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Gdp,
    Attn,
    Mlp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VLayer {
    physical: usize,
    kind: Kind,
    /// Loop index whose condition this layer sees. Input layers have none.
    cond: Option<usize>,
    /// Attention KV slot. Meaningless for the other kinds.
    cache: usize,
}

/// One virtual layer per executed block, physical weights repeated across loops.
fn schedule(
    n_input: usize,
    n_recurrent: usize,
    n_output: usize,
    n_loops: usize,
    pattern: &str,
    last_loop: bool,
) -> Result<Vec<VLayer>, String> {
    let physical = n_input + n_recurrent + n_output;
    let chars: Vec<u8> = pattern.bytes().collect();
    if chars.len() != physical {
        return Err(format!(
            "dory2.layer_pattern has {} chars, physical layers are {physical}",
            chars.len()
        ));
    }
    let kind_at = |p: usize| -> Result<Kind, String> {
        match chars[p] {
            b'M' => Ok(Kind::Gdp),
            b'*' => Ok(Kind::Attn),
            b'-' => Ok(Kind::Mlp),
            other => Err(format!(
                "dory2.layer_pattern has {:?}, expected M, * or -",
                other as char
            )),
        }
    };
    let mut out = Vec::with_capacity(n_input + n_recurrent * n_loops + n_output);
    for p in 0..n_input {
        out.push(VLayer {
            physical: p,
            kind: kind_at(p)?,
            cond: None,
            cache: out.len(),
        });
    }
    for k in 0..n_loops {
        for r in 0..n_recurrent {
            let p = n_input + r;
            let kind = kind_at(p)?;
            let il = out.len();
            let cache = if kind == Kind::Attn && last_loop {
                p
            } else {
                il
            };
            out.push(VLayer {
                physical: p,
                kind,
                cond: Some(k),
                cache,
            });
        }
    }
    let last = n_loops - 1;
    for o in 0..n_output {
        let p = n_input + n_recurrent + o;
        let il = out.len();
        out.push(VLayer {
            physical: p,
            kind: kind_at(p)?,
            cond: Some(last),
            cache: il,
        });
    }
    Ok(out)
}

struct Weight {
    handle: Handle,
    format: QuantFormat,
    in_dim: usize,
    out_dim: usize,
}

struct Emb {
    bytes: Vec<u8>,
    kind: u32,
    dim: usize,
    n_vocab: usize,
}

struct Cfg {
    n_embd: usize,
    n_ff: usize,
    n_input: usize,
    n_recurrent: usize,
    n_output: usize,
    n_loops: usize,
    max_loops: usize,
    n_cond: usize,
    adapter_rank: usize,
    input_mixing: bool,
    last_loop: bool,
    pattern: String,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    n_v: usize,
    sv: usize,
    n_k: usize,
    sk: usize,
    householder: usize,
    conv_k: usize,
    eps: f32,
    value_dim: usize,
    key_dim: usize,
    conv_dim: usize,
}

/// dory2 recurrent KV cache sharing across loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoryKvMode {
    LastLoop,
    PerLoop,
}

pub struct Dory2Arch {
    inf: Option<Inference>,
    eos_id: u32,
}

impl Dory2Arch {
    pub fn new(eos_id: u32) -> Self {
        Self { inf: None, eos_id }
    }

    pub fn setup(
        &mut self,
        gguf: &GgufFile,
        ctx: usize,
        cfg: &crate::TrunkConfig,
    ) -> Result<(), String> {
        self.inf = Some(Inference::load(gguf, ctx, self.eos_id, cfg)?);
        Ok(())
    }
}

impl ModelArch for Dory2Arch {
    fn name(&self) -> &'static str {
        "dory2"
    }

    fn n_layers(&self) -> usize {
        self.inf.as_ref().map(|i| i.layers.len()).unwrap_or(0)
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<crate::GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate(prompt_ids, max_tokens, quiet)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<crate::GenReport, String> {
        let inf = self.inf.as_mut().ok_or("arch not set up")?;
        inf.generate_stream(prompt_ids, options, quiet, on_token)
    }
}

struct Inference {
    client: Client,
    ctx: usize,
    eos_id: u32,
    cfg: Cfg,
    layers: Vec<VLayer>,
    weights: HashMap<String, Weight>,
    emb: Emb,
    output_name: String,
    ids: Handle,
    tok_out: Handle,
    hidden: Handle,
    norm: Handle,
    proj: Handle,
    scale: Handle,
    shift: Handle,
    loop_in: Handle,
    state: Handle,
    input_h: Handle,
    alpha_sp: Handle,
    up: Handle,
    q: Handle,
    k: Handle,
    v: Handle,
    z: Handle,
    alpha: Handle,
    beta: Handle,
    mixed: Handle,
    conv: Handle,
    qn: Handle,
    kn: Handle,
    y: Handle,
    aq: Handle,
    ak: Handle,
    av: Handle,
    attn: Handle,
    scores: Handle,
    adapter: Handle,
    cond_in: Handle,
    cond_mid: Handle,
    conds: Vec<Handle>,
    qact: Handle,
    qact_scale: Handle,
    logits: Handle,
    argmax_vals: Handle,
    argmax_idxs: Handle,
    kv: HashMap<usize, (Handle, Handle)>,
    gdp: HashMap<usize, Handle>,
    ring: HashMap<usize, Handle>,
    prefix: Option<crate::prefix::Cache>,
    kv_ops: u64,
    sampler_calls: u64,
    /// Token index the conv and the attention cache write this step.
    token_pos: usize,
    /// Tokens the device state already holds, so a warm turn steps only its new
    /// tail instead of the whole conversation.
    stepped: crate::stepped::Stepped,
}

impl Inference {
    fn load(
        gguf: &GgufFile,
        ctx: usize,
        eos_id: u32,
        trunk_cfg: &crate::TrunkConfig,
    ) -> Result<Self, String> {
        let cfg = read_cfg(gguf, trunk_cfg)?;
        let layers = schedule(
            cfg.n_input,
            cfg.n_recurrent,
            cfg.n_output,
            cfg.n_loops,
            &cfg.pattern,
            cfg.last_loop,
        )?;
        let client = cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(
            &cubecl::wgpu::WgpuDevice::default(),
        );
        let has_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
        let mut weights = HashMap::new();
        let mut emb = None;
        for t in &gguf.tensors {
            let bytes = gguf.read_tensor_bytes_at(t)?;
            let bytes = bytes.as_slice();
            let in_dim = t.shape[0] as usize;
            let out_dim = t.shape.get(1).copied().unwrap_or(1) as usize;
            if t.name == "token_embd.weight" {
                if out_dim != cfg.n_embd && in_dim != cfg.n_embd {
                    return Err(format!(
                        "token_embd is {out_dim}x{in_dim}, embedding is {}",
                        cfg.n_embd
                    ));
                }
                // GGUF stores ne[0] as the row length. A tied table is [embd, vocab].
                let (dim, n_vocab) = if in_dim == cfg.n_embd {
                    (in_dim, out_dim)
                } else {
                    (out_dim, in_dim)
                };
                emb = Some(Emb {
                    bytes: bytes.to_vec(),
                    kind: t.kind,
                    dim,
                    n_vocab,
                });
                if has_output {
                    continue;
                }
            }
            let (handle, format, din, dout) =
                upload(&client, &t.name, t.kind, bytes, in_dim, out_dim)?;
            weights.insert(
                t.name.clone(),
                Weight {
                    handle,
                    format,
                    in_dim: din,
                    out_dim: dout,
                },
            );
        }
        let emb = emb.ok_or("missing token_embd.weight")?;
        let output_name = if has_output {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let n_vocab = weights
            .get(output_name)
            .map(|w| w.out_dim)
            .unwrap_or(emb.n_vocab);
        check_conv(&weights, &cfg)?;
        let arch = format!(
            "dory2 embd={} ff={} layers={} loops={} max_loops={} input={} recurrent={} output={} heads={} kv={} hd={} v={} sk={} sv={} conv={} dim={} last_loop={} pattern={}",
            cfg.n_embd,
            cfg.n_ff,
            layers.len(),
            cfg.n_loops,
            cfg.max_loops,
            cfg.n_input,
            cfg.n_recurrent,
            cfg.n_output,
            cfg.n_heads,
            cfg.n_kv,
            cfg.head_dim,
            cfg.n_v,
            cfg.sk,
            cfg.sv,
            cfg.conv_k,
            cfg.conv_dim,
            cfg.last_loop,
            cfg.pattern,
        );
        let prefix = crate::prefix::Cache::open(&gguf.path, gguf, &arch, &trunk_cfg.prefix);

        let mut kv = HashMap::new();
        let mut gdp = HashMap::new();
        let mut ring = HashMap::new();
        for (il, layer) in layers.iter().enumerate() {
            match layer.kind {
                Kind::Attn => {
                    kv.entry(layer.cache).or_insert_with(|| {
                        let k = alloc_f32(&client, ctx * cfg.n_kv * cfg.head_dim);
                        let v = alloc_f32(&client, ctx * cfg.n_kv * cfg.head_dim);
                        Ops::zero(&client, &k, ctx * cfg.n_kv * cfg.head_dim);
                        Ops::zero(&client, &v, ctx * cfg.n_kv * cfg.head_dim);
                        (k, v)
                    });
                }
                Kind::Gdp => {
                    let s = alloc_f32(&client, cfg.n_v * cfg.sk * cfg.sv);
                    let r = alloc_f32(&client, cfg.conv_k * cfg.conv_dim);
                    Ops::zero(&client, &s, cfg.n_v * cfg.sk * cfg.sv);
                    Ops::zero(&client, &r, cfg.conv_k * cfg.conv_dim);
                    gdp.insert(il, s);
                    ring.insert(il, r);
                }
                Kind::Mlp => {}
            }
        }

        let c = &client;
        let n = cfg.n_embd;
        let mut inf = Self {
            client: client.clone(),
            ctx,
            eos_id,
            cfg,
            layers,
            weights,
            emb,
            output_name: output_name.to_string(),
            ids: client.create_from_slice(&vec![0u8; ctx * 4]),
            tok_out: client.create_from_slice(&[0u8; 4]),
            hidden: alloc_f32(c, n),
            norm: alloc_f32(c, n),
            proj: alloc_f32(c, n.max(inf_ff_placeholder())),
            scale: alloc_f32(c, n),
            shift: alloc_f32(c, n),
            loop_in: alloc_f32(c, n),
            state: alloc_f32(c, n),
            input_h: alloc_f32(c, n),
            alpha_sp: alloc_f32(c, n),
            up: alloc_f32(c, 1),
            q: alloc_f32(c, 1),
            k: alloc_f32(c, 1),
            v: alloc_f32(c, 1),
            z: alloc_f32(c, 1),
            alpha: alloc_f32(c, 1),
            beta: alloc_f32(c, 1),
            mixed: alloc_f32(c, 1),
            conv: alloc_f32(c, 1),
            qn: alloc_f32(c, 1),
            kn: alloc_f32(c, 1),
            y: alloc_f32(c, 1),
            aq: alloc_f32(c, 1),
            ak: alloc_f32(c, 1),
            av: alloc_f32(c, 1),
            attn: alloc_f32(c, 1),
            scores: alloc_f32(c, 1),
            adapter: alloc_f32(c, 1),
            cond_in: alloc_f32(c, 1),
            cond_mid: alloc_f32(c, 1),
            conds: Vec::new(),
            qact: alloc_f32(c, 1),
            qact_scale: alloc_f32(c, 1),
            logits: alloc_f32(c, n_vocab),
            argmax_vals: alloc_f32(c, ARGMAX_CHUNKS),
            argmax_idxs: alloc_f32(c, ARGMAX_CHUNKS),
            kv,
            gdp,
            ring,
            prefix,
            kv_ops: 0,
            sampler_calls: 0,
            token_pos: 0,
            stepped: Default::default(),
        };
        // The sizes above depend on cfg, which moved. Resize from cfg now.
        inf.alloc_work();
        inf.prepare_constants()?;
        tracing::info!(
            loops = inf.cfg.n_loops,
            max_loops = inf.cfg.max_loops,
            layers = inf.layers.len(),
            kv = if inf.cfg.last_loop {
                "last_loop"
            } else {
                "per_loop"
            },
            "dory2 loaded"
        );
        Ok(inf)
    }

    fn alloc_work(&mut self) {
        let c = &self.client;
        let g = &self.cfg;
        let n = g.n_embd;
        self.proj = alloc_f32(c, n.max(g.n_ff).max(g.householder * g.n_v));
        self.up = alloc_f32(c, g.n_ff.max(g.n_cond));
        self.q = alloc_f32(c, g.key_dim);
        self.k = alloc_f32(c, g.householder * g.key_dim);
        self.v = alloc_f32(c, g.householder * g.value_dim);
        self.z = alloc_f32(c, g.value_dim);
        self.alpha = alloc_f32(c, g.n_v);
        self.beta = alloc_f32(c, g.householder * g.n_v);
        self.mixed = alloc_f32(c, g.conv_dim);
        self.conv = alloc_f32(c, g.conv_dim);
        self.qn = alloc_f32(c, g.key_dim);
        self.kn = alloc_f32(c, g.householder * g.key_dim);
        self.y = alloc_f32(c, g.value_dim);
        self.aq = alloc_f32(c, g.n_heads * g.head_dim);
        self.ak = alloc_f32(c, g.n_kv * g.head_dim);
        self.av = alloc_f32(c, g.n_kv * g.head_dim);
        self.attn = alloc_f32(c, g.n_heads * g.head_dim);
        self.scores = alloc_f32(c, g.n_heads * self.ctx);
        self.adapter = alloc_f32(c, g.adapter_rank.max(1));
        self.cond_in = alloc_f32(c, g.n_cond * 2);
        self.cond_mid = alloc_f32(c, g.n_cond);
        self.conds = (0..g.n_loops).map(|_| alloc_f32(c, g.n_cond)).collect();
        let qn = g.n_ff.max(g.n_embd);
        self.qact = alloc_f32(c, qn);
        self.qact_scale = alloc_f32(c, qn / 32);
    }

    fn prepare_constants(&mut self) -> Result<(), String> {
        let alpha = self.weight("state_alpha.weight")?.handle.clone();
        DoryKernels::softplus(&self.client, &alpha, &self.alpha_sp, self.cfg.n_embd);
        for k in 0..self.cfg.n_loops {
            let progress = (k + 1) as f32 / self.cfg.n_loops as f32;
            let budget =
                (self.cfg.n_loops.min(self.cfg.max_loops) as f32) / self.cfg.max_loops as f32;
            let input = condition_embed(progress, budget, self.cfg.n_cond);
            self.write_f32(&self.cond_in, &input);
            self.project("loop_cond_up.weight", &self.cond_in, &self.cond_mid)?;
            DoryKernels::silu(&self.client, &self.cond_mid, &self.up, self.cfg.n_cond);
            let cond = self.conds[k].clone();
            self.project("loop_cond_down.weight", &self.up, &cond)?;
        }
        Ok(())
    }

    fn weight(&self, name: &str) -> Result<&Weight, String> {
        self.weights
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    fn project(&self, name: &str, act: &Handle, out: &Handle) -> Result<(), String> {
        let (format, handle, in_dim, out_dim) = {
            let w = self.weight(name)?;
            (w.format, w.handle.clone(), w.in_dim, w.out_dim)
        };
        let c = &self.client;
        if format == QuantFormat::F32 {
            Ops::matvec(
                c,
                format,
                &handle,
                act,
                &self.qact_scale,
                out,
                out_dim,
                in_dim,
            );
        } else {
            if in_dim % 32 != 0 {
                return Err(format!("{name} in_dim {in_dim} is not a multiple of 32"));
            }
            Ops::quantize_q8(c, act, &self.qact, &self.qact_scale, in_dim);
            Ops::matvec(
                c,
                format,
                &handle,
                &self.qact,
                &self.qact_scale,
                out,
                out_dim,
                in_dim,
            );
        }
        if let Some(stem) = name.strip_suffix(".weight") {
            let key = format!("{stem}.bias");
            if let Some(bias) = self.weights.get(&key) {
                DoryKernels::add_bias(c, out, &bias.handle, out_dim);
            }
        }
        Ok(())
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
        for s in self.gdp.values() {
            let g = &self.cfg;
            Ops::zero(c, s, g.n_v * g.sk * g.sv);
        }
        for r in self.ring.values() {
            let g = &self.cfg;
            Ops::zero(c, r, g.conv_k * g.conv_dim);
        }
        self.kv_ops = 0;
        self.sampler_calls = 0;
        self.stepped.clear();
    }

    fn embed_at(&self, pos: usize) -> Result<(), String> {
        let id = self.read_id(pos)?;
        if id as usize >= self.emb.n_vocab {
            return Err(format!("token {id} is outside the embedding table"));
        }
        let row_bytes = hoshino_num::row_bytes(self.emb.kind, self.emb.dim)
            .ok_or_else(|| format!("embedding kind {} cannot be dequantized", self.emb.kind))?;
        let start = id as usize * row_bytes;
        let row = dequant_row(
            self.emb.kind,
            &self.emb.bytes[start..start + row_bytes],
            self.emb.dim,
        )?;
        self.write_f32(&self.hidden, &row);
        Ok(())
    }

    fn forward(&mut self, pos: usize) -> Result<(), String> {
        if pos + 1 > 65535 {
            return Err(format!(
                "dory2 attention grid x is capped at 65535; context {} exceeds that",
                self.ctx
            ));
        }
        self.token_pos = pos;
        self.embed_at(pos)?;
        let n_input = self.cfg.n_input;
        let n_rec = self.cfg.n_recurrent;
        let n_loops = self.cfg.n_loops;
        let recurrent_end = n_input + n_rec * n_loops;
        for il in 0..n_input {
            self.sublayer(il)?;
        }
        let c = self.client.clone();
        Ops::copy_f32(&c, &self.hidden, 0, &self.input_h, 0, self.cfg.n_embd);
        Ops::copy_f32(&c, &self.hidden, 0, &self.state, 0, self.cfg.n_embd);
        for k in 0..n_loops {
            Ops::copy_f32(&c, &self.state, 0, &self.loop_in, 0, self.cfg.n_embd);
            Ops::add_inplace(&c, &self.loop_in, &self.input_h, self.cfg.n_embd);
            Ops::copy_f32(&c, &self.loop_in, 0, &self.hidden, 0, self.cfg.n_embd);
            if k > 0 {
                self.entry(k)?;
            }
            let begin = n_input + k * n_rec;
            for il in begin..begin + n_rec {
                self.sublayer(il)?;
            }
            self.mix_state(k)?;
        }
        Ops::copy_f32(&c, &self.state, 0, &self.hidden, 0, self.cfg.n_embd);
        for il in recurrent_end..self.layers.len() {
            self.sublayer(il)?;
        }
        self.output_head()
    }

    fn entry(&mut self, k: usize) -> Result<(), String> {
        let c = self.client.clone();
        let n = self.cfg.n_embd;
        let norm_w = self.weight("loop_entry_norm.weight")?.handle.clone();
        Ops::rms_norm_heads(&c, &self.hidden, &norm_w, &self.norm, 1, n, n, self.cfg.eps);
        let cond = self.conds[k].clone();
        self.project("loop_entry_gamma.weight", &cond, &self.scale)?;
        self.project("loop_entry_beta.weight", &cond, &self.shift)?;
        DoryKernels::film(&c, &self.norm, &self.scale, &self.shift, &self.hidden, n);
        if self.cfg.input_mixing {
            self.project("loop_input_mix.weight", &cond, &self.scale)?;
            DoryKernels::mul(&c, &self.input_h, &self.scale, &self.proj, n);
            Ops::add_inplace(&c, &self.hidden, &self.proj, n);
        }
        Ok(())
    }

    fn mix_state(&mut self, k: usize) -> Result<(), String> {
        let c = self.client.clone();
        let n = self.cfg.n_embd;
        self.project("state_update.weight", &self.loop_in, &self.proj)?;
        DoryKernels::sigmoid_mul(&c, &self.proj, &self.alpha_sp, &self.shift, n);
        let cond = self.conds[k].clone();
        self.project("loop_exit_gate.weight", &cond, &self.scale)?;
        let add = if k == 0 { 1.0 } else { 0.0 };
        DoryKernels::state_mix(
            &c,
            &self.state,
            &self.hidden,
            &self.shift,
            &self.scale,
            n,
            add,
        );
        Ok(())
    }

    fn sublayer(&mut self, il: usize) -> Result<(), String> {
        let layer = self.layers[il];
        let c = self.client.clone();
        let n = self.cfg.n_embd;
        let p = layer.physical;
        let norm_name = format!("blk.{p}.attn_norm.weight");
        let norm_w = self.weight(&norm_name)?.handle.clone();
        Ops::rms_norm_heads(&c, &self.hidden, &norm_w, &self.norm, 1, n, n, self.cfg.eps);
        let mut act = self.norm.clone();
        if let Some(k) = layer.cond {
            let cond = self.conds[k].clone();
            self.project(&format!("blk.{p}.loop_gamma.weight"), &cond, &self.scale)?;
            self.project(&format!("blk.{p}.loop_beta.weight"), &cond, &self.shift)?;
            DoryKernels::film(&c, &self.norm, &self.scale, &self.shift, &self.proj, n);
            if self.cfg.adapter_rank > 0 {
                self.project(
                    &format!("blk.{p}.loop_adapter_down.weight"),
                    &self.proj,
                    &self.adapter,
                )?;
                self.project(
                    &format!("blk.{p}.loop_adapter_gate.weight"),
                    &cond,
                    &self.scale,
                )?;
                DoryKernels::mul(
                    &c,
                    &self.adapter,
                    &self.scale,
                    &self.adapter,
                    self.cfg.adapter_rank,
                );
                self.project(
                    &format!("blk.{p}.loop_adapter_up.weight"),
                    &self.adapter,
                    &self.norm,
                )?;
                Ops::add_inplace(&c, &self.proj, &self.norm, n);
            }
            act = self.proj.clone();
        }
        match layer.kind {
            Kind::Gdp => self.gdp(il, p, &act)?,
            Kind::Attn => self.attn(p, layer.cache, &act)?,
            Kind::Mlp => self.mlp(p, &act)?,
        }
        if let Some(cond_idx) = layer.cond {
            let cond = self.conds[cond_idx].clone();
            self.project(&format!("blk.{p}.loop_gate.weight"), &cond, &self.scale)?;
            DoryKernels::mul_shift(&c, &self.proj, &self.scale, &self.proj, n, 1.0);
        }
        Ops::add_inplace(&c, &self.hidden, &self.proj, n);
        Ok(())
    }

    fn gdp(&mut self, il: usize, p: usize, act: &Handle) -> Result<(), String> {
        let c = self.client.clone();
        let value_dim = self.cfg.value_dim;
        let key_dim = self.cfg.key_dim;
        let householder = self.cfg.householder;
        let n_v = self.cfg.n_v;
        let n_k = self.cfg.n_k;
        let sk = self.cfg.sk;
        let sv = self.cfg.sv;
        let conv_dim = self.cfg.conv_dim;
        let conv_k = self.cfg.conv_k;
        let eps = self.cfg.eps;
        self.project(&format!("blk.{p}.attn_v.weight"), act, &self.v)?;
        self.project(&format!("blk.{p}.attn_k.weight"), act, &self.k)?;
        self.project(&format!("blk.{p}.attn_q.weight"), act, &self.q)?;
        let gate = if self
            .weights
            .contains_key(&format!("blk.{p}.attn_qkv_gate.weight"))
        {
            format!("blk.{p}.attn_qkv_gate.weight")
        } else {
            format!("blk.{p}.attn_gate.weight")
        };
        self.project(&gate, act, &self.z)?;
        self.project(&format!("blk.{p}.ssm_alpha.weight"), act, &self.alpha)?;
        self.project(&format!("blk.{p}.ssm_beta.weight"), act, &self.beta)?;
        DoryKernels::pack_gdp(
            &c,
            &self.v,
            &self.k,
            &self.q,
            &self.mixed,
            value_dim,
            key_dim,
            householder,
        );
        let wconv = self
            .weight(&format!("blk.{p}.ssm_conv1d.weight"))?
            .handle
            .clone();
        let ring = self.ring[&il].clone();
        let pos = self.token_pos;
        DoryKernels::conv_silu(
            &c,
            &self.mixed,
            &ring,
            &wconv,
            &self.conv,
            pos,
            conv_dim,
            conv_k,
        );
        let k_off = householder * value_dim;
        let q_off = k_off + householder * key_dim;
        Ops::copy_f32(&c, &self.conv, q_off, &self.qn, 0, key_dim);
        Ops::copy_f32(&c, &self.conv, k_off, &self.kn, 0, householder * key_dim);
        Ops::l2norm_heads(&c, &self.qn, &self.q, n_k, sk, 1e-6, 1.0);
        Ops::l2norm_heads(&c, &self.kn, &self.k, householder * n_k, sk, 1e-6, 1.0);
        let dt = self.weight(&format!("blk.{p}.ssm_dt.bias"))?.handle.clone();
        let a = self.vec_handle(&format!("blk.{p}.ssm_a"))?;
        let state = self.gdp[&il].clone();
        DoryKernels::gdp_step(
            &c,
            &self.q,
            &self.k,
            &self.conv,
            &self.alpha,
            &dt,
            &a,
            &self.beta,
            &state,
            &self.y,
            n_v,
            n_k,
            sk,
            sv,
            householder,
        );
        let norm = self
            .weight(&format!("blk.{p}.ssm_norm.weight"))?
            .handle
            .clone();
        let group = value_dim / n_k;
        // `mixed` is free after the conv. Writing the gated output over `z`
        // would race the SiLU read.
        DoryKernels::gdp_out(&c, &self.y, &self.z, &norm, &self.mixed, n_k, group, eps);
        self.project(&format!("blk.{p}.ssm_out.weight"), &self.mixed, &self.proj)
    }

    fn attn(&mut self, p: usize, cache: usize, act: &Handle) -> Result<(), String> {
        let c = self.client.clone();
        let n_heads = self.cfg.n_heads;
        let n_kv = self.cfg.n_kv;
        let head_dim = self.cfg.head_dim;
        let ctx = self.ctx;
        self.project(&format!("blk.{p}.attn_q.weight"), act, &self.aq)?;
        self.project(&format!("blk.{p}.attn_k.weight"), act, &self.ak)?;
        self.project(&format!("blk.{p}.attn_v.weight"), act, &self.av)?;
        let (kcache, vcache) = self
            .kv
            .get(&cache)
            .cloned()
            .ok_or_else(|| format!("missing attention cache {cache}"))?;
        let pos = self.token_pos;
        Ops::kv_store(
            &c, &self.ak, &self.av, &kcache, &vcache, pos, n_kv, head_dim, ctx,
        );
        self.kv_ops += 1;
        let seq = pos + 1;
        let scale = 1.0 / (head_dim as f32).sqrt();
        Ops::attn_scores(
            &c,
            &self.aq,
            &kcache,
            &self.scores,
            n_heads,
            n_kv,
            head_dim,
            seq,
            ctx,
            scale,
            0,
        );
        Ops::attn_softmax(&c, &self.scores, n_heads, seq, ctx, 0);
        Ops::attn_output(
            &c,
            &self.scores,
            &vcache,
            &self.attn,
            n_heads,
            n_kv,
            head_dim,
            seq,
            ctx,
            0,
        );
        self.project(
            &format!("blk.{p}.attn_output.weight"),
            &self.attn,
            &self.proj,
        )
    }

    fn mlp(&mut self, p: usize, act: &Handle) -> Result<(), String> {
        self.project(&format!("blk.{p}.ffn_up.weight"), act, &self.up)?;
        DoryKernels::relu2(&self.client, &self.up, &self.up, self.cfg.n_ff);
        self.project(&format!("blk.{p}.ffn_down.weight"), &self.up, &self.proj)
    }

    fn output_head(&mut self) -> Result<(), String> {
        let c = self.client.clone();
        let n = self.cfg.n_embd;
        let w = self.weight("output_norm.weight")?.handle.clone();
        Ops::rms_norm_heads(&c, &self.hidden, &w, &self.norm, 1, n, n, self.cfg.eps);
        let name = self.output_name.clone();
        self.project(&name, &self.norm, &self.logits)?;
        let vocab = self.weight(&name)?.out_dim;
        Ops::argmax(
            &c,
            &self.logits,
            &self.argmax_vals,
            &self.argmax_idxs,
            &self.tok_out,
            vocab,
            ARGMAX_CHUNKS,
        );
        self.sampler_calls += 1;
        Ok(())
    }

    fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        quiet: bool,
    ) -> Result<crate::GenReport, String> {
        let options = crate::GenerateOptions::greedy(max_tokens);
        self.generate_stream(prompt_ids, &options, quiet, &mut |_| true)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<crate::GenReport, String> {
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
            return Ok(crate::GenReport::cancelled(prompt_ids.len()));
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
        let t0 = Instant::now();
        let mut progress = crate::progress::Progress::prefill(quiet, prompt_len);
        let mut prefilled = resume;
        let mut prefill_cancelled = false;
        for pos in resume..prompt_len {
            if options.is_cancelled() {
                prefill_cancelled = true;
                break;
            }
            self.forward(pos)?;
            self.stepped.record(&[prompt_ids[pos]]);
            prefilled = pos + 1;
            progress.step(prefilled);
            if options.is_cancelled() {
                prefill_cancelled = true;
                break;
            }
            if prefilled == prompt_len || crate::prefix::should_store(prefilled, prompt_len) {
                self.store_prefix(prompt_ids, prefilled);
                let boundary = options.cache_boundary;
                if prefilled == prompt_len && boundary > 0 && boundary < prompt_len {
                    self.store_prefix_at(prompt_ids, boundary);
                }
            }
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
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !prefill_cancelled {
            progress.prefill_done(prefilled);
        }
        let computed = prefilled.saturating_sub(resume);
        let mut vram_peak_mb = vram_used_mb();
        let mut generated: Vec<Token> = Vec::with_capacity(max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut last = 0u32;
        let mut stop = crate::StopReason::MaxTokens;
        if prefill_cancelled || options.is_cancelled() {
            stop = crate::StopReason::Cancelled;
        } else {
            last = self.pick(&mut sampler, &generated, &history, options)?;
            generated.push(Token::plain(last));
            history.push(last);
            if options.is_cancelled() || !on_token(last) {
                stop = crate::StopReason::Cancelled;
            } else if last == self.eos_id && !options.sample.ignore_eos {
                stop = crate::StopReason::Eos;
            }
        }
        let mut decode_ms = 0.0;
        let mut steps = 0usize;
        let mut decode_progress = crate::progress::Progress::decode(quiet, max_tokens);
        for step in 0..max_tokens.saturating_sub(1) {
            if stop != crate::StopReason::MaxTokens {
                break;
            }
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let pos = prompt_ids.len() + step;
            let t1 = Instant::now();
            Ops::set_id(&self.client, &self.ids, self.ctx, pos, last);
            self.forward(pos)?;
            self.stepped.record(&[last]);
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let tok = self.pick(&mut sampler, &generated, &history, options)?;
            if options.is_cancelled() {
                stop = crate::StopReason::Cancelled;
                break;
            }
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            vram_peak_mb = vram_peak_mb.max(vram_used_mb());
            decode_ms += ms;
            steps += 1;
            generated.push(Token::plain(tok));
            history.push(tok);
            last = tok;
            decode_progress.step(generated.len());
            if tok == self.eos_id && !options.sample.ignore_eos {
                stop = crate::StopReason::Eos;
                break;
            }
            if !on_token(tok) {
                stop = crate::StopReason::Cancelled;
                break;
            }
        }
        if stop == crate::StopReason::Cancelled {
            hoshino_kernels::backend::sync();
        }
        vram_peak_mb = vram_peak_mb.max(vram_used_mb());
        decode_progress.decode_done(generated.len());
        let decode_ms_per_tok = if steps > 0 {
            decode_ms / steps as f64
        } else {
            0.0
        };
        let prefill_tok_s = if prefill_ms > 0.0 && computed > 0 {
            computed as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        Ok(crate::GenReport {
            tokens: generated,
            prefill_ms,
            prefill_tok_s,
            decode_ms_per_tok,
            decode_tok_s: if decode_ms_per_tok > 0.0 {
                1000.0 / decode_ms_per_tok
            } else {
                0.0
            },
            counters: crate::Counters {
                kv_ops: self.kv_ops,
                sampler_calls: self.sampler_calls,
                ..Default::default()
            },
            prefix_cached: resume,
            vram_peak_mb,
            stop_reason: stop,
            ..crate::GenReport::new(prompt_ids.len())
        })
    }

    fn pick(
        &mut self,
        sampler: &mut crate::Sampler,
        generated: &[crate::Token],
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
        let vocab = self.weight(&self.output_name)?.out_dim;
        let mut logits = self.read_f32(&self.logits, vocab)?;
        Ok(sampler.sample(&mut logits, history, self.eos_id))
    }

    fn vec_handle(&self, name: &str) -> Result<Handle, String> {
        if let Some(w) = self.weights.get(name) {
            return Ok(w.handle.clone());
        }
        self.weight(&format!("{name}.weight"))
            .map(|w| w.handle.clone())
    }

    fn read_id(&self, pos: usize) -> Result<u32, String> {
        let bytes = self
            .client
            .read_one(self.ids.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        let off = pos * 4;
        if bytes.len() < off + 4 {
            return Err("token id buffer is short".into());
        }
        Ok(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]))
    }

    fn read_tok(&self) -> u32 {
        let bytes = self
            .client
            .read_one(self.tok_out.clone())
            .map(|b| b.to_vec())
            .unwrap_or_default();
        if bytes.len() < 4 {
            return 0;
        }
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    fn read_f32(&self, handle: &Handle, n: usize) -> Result<Vec<f32>, String> {
        let bytes = self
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

    fn write_f32(&self, handle: &Handle, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.client.write(handle, Bytes::from_elems(bytes));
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
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sub = handle
            .clone()
            .offset_start(0)
            .offset_end(((total_elems - vals.len()) * 4) as u64);
        self.client.write(&sub, Bytes::from_elems(bytes));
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
        let gdp_len = self.cfg.n_v * self.cfg.sk * self.cfg.sv;
        let mut gdp_layers: Vec<usize> = self.gdp.keys().copied().collect();
        gdp_layers.sort();
        for il in gdp_layers {
            let state = snap.gdn(il)?;
            if state.len() != gdp_len {
                return Err(format!("gdp layer {il} has the wrong length"));
            }
            self.write_f32_prefix(&self.gdp[&il], gdp_len, &state)?;
        }
        let ring_len = self.cfg.conv_k * self.cfg.conv_dim;
        let mut ring_layers: Vec<usize> = self.ring.keys().copied().collect();
        ring_layers.sort();
        for il in ring_layers {
            let ring = snap.conv(il)?;
            if ring.len() != ring_len {
                return Err(format!("ring layer {il} has the wrong length"));
            }
            self.write_f32_prefix(&self.ring[&il], ring_len, &ring)?;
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
        let gdp_len = self.cfg.n_v * self.cfg.sk * self.cfg.sv;
        let mut gdp_layers: Vec<usize> = self.gdp.keys().copied().collect();
        gdp_layers.sort();
        let mut gdn = Vec::with_capacity(gdp_layers.len());
        for il in gdp_layers {
            gdn.push((il, self.read_f32(&self.gdp[&il], gdp_len)?));
        }
        let ring_len = self.cfg.conv_k * self.cfg.conv_dim;
        let mut ring_layers: Vec<usize> = self.ring.keys().copied().collect();
        ring_layers.sort();
        let mut conv = Vec::with_capacity(ring_layers.len());
        for il in ring_layers {
            conv.push((il, self.read_f32(&self.ring[&il], ring_len)?));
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

    fn set_ids(&mut self, ids: &[u32]) {
        let mut bytes = Vec::with_capacity(self.ctx * 4);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        bytes.resize(self.ctx * 4, 0);
        self.ids = self.client.create_from_slice(&bytes);
    }
}

/// Placeholder so the struct literal can size `proj` before `cfg` moves. Replaced in `alloc_work`.
fn inf_ff_placeholder() -> usize {
    1
}

fn alloc_f32(client: &Client, n: usize) -> Handle {
    client.empty(n * size_of::<f32>())
}

fn vram_used_mb() -> f64 {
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

fn upload(
    client: &Client,
    name: &str,
    kind: u32,
    bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Result<(Handle, QuantFormat, usize, usize), String> {
    let fmt = QuantFormat::from_kind(kind)
        .ok_or_else(|| format!("tensor {name} has unsupported kind {kind}"))?;
    if packed_matvec(fmt, in_dim) && out_dim > 1 {
        let mut padded = bytes.to_vec();
        padded.extend_from_slice(&[0u8; 4]);
        return Ok((client.create_from_slice(&padded), fmt, in_dim, out_dim));
    }
    if fmt == QuantFormat::F32 && (out_dim == 1 || in_dim == 1) {
        return Ok((
            client.create_from_slice(bytes),
            QuantFormat::F32,
            in_dim,
            out_dim,
        ));
    }
    // Biases, norms, the conv and any F16/BF16 vector become f32. A full
    // BF16 matrix is not a matvec this engine runs.
    let elems = in_dim.saturating_mul(out_dim);
    if elems * 4 > DEQUANT_LIMIT {
        return Err(format!(
            "tensor {name} is {} and too wide to dequantize ({in_dim}x{out_dim}); use a Q4_K, Q5_K, Q6_K or Q8_0 file",
            fmt.name
        ));
    }
    let mut flat = Vec::with_capacity(elems);
    for row in 0..out_dim {
        let row_bytes = hoshino_num::row_bytes(kind, in_dim)
            .ok_or_else(|| format!("{name}: kind {kind} row of {in_dim} is not block aligned"))?;
        let start = row * row_bytes;
        flat.extend(dequant_row(kind, &bytes[start..start + row_bytes], in_dim)?);
    }
    let raw = f32_bytes(&flat);
    Ok((
        client.create_from_slice(&raw),
        QuantFormat::F32,
        in_dim,
        out_dim,
    ))
}

fn packed_matvec(fmt: QuantFormat, in_dim: usize) -> bool {
    match fmt {
        QuantFormat::F32 => in_dim >= 32 && in_dim.is_multiple_of(32),
        QuantFormat::Q4_K | QuantFormat::Q5_K | QuantFormat::Q6_K => {
            in_dim.is_multiple_of(256) && in_dim > 0
        }
        QuantFormat::Q8_0 | QuantFormat::Q4_0 | QuantFormat::Q2_0 => {
            in_dim.is_multiple_of(32) && in_dim > 0
        }
        QuantFormat::PQ2_0 => in_dim.is_multiple_of(128) && in_dim > 0,
        _ => false,
    }
}

fn check_conv(weights: &HashMap<String, Weight>, cfg: &Cfg) -> Result<(), String> {
    for p in 0..cfg.n_input + cfg.n_recurrent + cfg.n_output {
        let Some(w) = weights.get(&format!("blk.{p}.ssm_conv1d.weight")) else {
            continue;
        };
        if w.in_dim != cfg.conv_k || w.out_dim != cfg.conv_dim {
            return Err(format!(
                "blk.{p}.ssm_conv1d is {}x{}, expected {}x{}",
                w.out_dim, w.in_dim, cfg.conv_dim, cfg.conv_k
            ));
        }
        if w.format != QuantFormat::F32 {
            return Err(format!(
                "blk.{p}.ssm_conv1d stayed {}, the conv reads f32",
                w.format.name
            ));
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

/// `[cos(100·v·f) | sin]` with `f = 100^(-i / half)`, twice.
///
/// The base is 100. The llama.cpp graph at `957aeb2` uses 10000, which is
/// the usual positional base and not the one this model was trained with.
fn condition_embed(progress: f32, budget: f32, n_cond: usize) -> Vec<f32> {
    let half = n_cond / 2;
    let scale = -(100.0f32).ln() / half as f32;
    let mut freq = vec![0.0f32; half];
    for (i, f) in freq.iter_mut().enumerate() {
        *f = (scale * i as f32).exp();
    }
    let embed = |value: f32| {
        let mut out = vec![0.0f32; n_cond];
        for i in 0..half {
            let arg = freq[i] * 100.0 * value;
            out[i] = arg.cos();
            out[half + i] = arg.sin();
        }
        out
    };
    let mut cur = embed(progress);
    cur.extend(embed(budget));
    cur
}

fn read_cfg(gguf: &GgufFile, cfg: &crate::TrunkConfig) -> Result<Cfg, String> {
    let meta = &gguf.metadata;
    let need = |key: &str| -> Result<usize, String> {
        metadata_u64(meta, key)
            .map(|v| v as usize)
            .ok_or_else(|| format!("GGUF is missing {key}"))
    };
    let n_embd = need("dory2.embedding_length")?;
    let n_ff = need("dory2.feed_forward_length")?;
    let n_input = need("dory2.input_layer_count")?;
    let n_recurrent = need("dory2.recurrent_layer_count")?;
    let n_output = need("dory2.output_layer_count")?;
    let file_loops = need("dory2.num_loops")?;
    let max_loops = need("dory2.loop_conditioning.max_loops")?;
    let n_loops = loops_override(cfg.dory_loops, file_loops, max_loops)?;
    let n_cond = need("dory2.loop_conditioning.hidden_size")?;
    let adapter_rank = metadata_u64(meta, "dory2.loop_adapter_rank").unwrap_or(0) as usize;
    let pattern = metadata_str(meta, "dory2.layer_pattern")
        .ok_or("GGUF is missing dory2.layer_pattern")?
        .to_string();
    let input_mixing = meta_bool(meta, "dory2.loop_input_mixing").unwrap_or(false);
    let mode = metadata_str(meta, "dory2.recurrent_kv_cache_mode").unwrap_or("last_loop");
    let last_loop = kv_override(cfg.dory_kv, mode)?;
    let n_heads = need("dory2.attention.head_count")?;
    let n_kv = need("dory2.attention.head_count_kv")?;
    let head_dim = need("dory2.attention.key_length")?;
    let value_dim = need("dory2.ssm.inner_size")?;
    let n_k = need("dory2.ssm.group_count")?;
    let sk = need("dory2.ssm.state_size")?;
    // Value heads. `ssm.time_step_rank` is hv; the head width is inner/hv
    // (32 on the 4B), not the attention key length.
    let n_v = need("dory2.ssm.time_step_rank")?;
    if n_v == 0 || value_dim % n_v != 0 {
        return Err(format!(
            "GDP value heads {n_v} do not divide inner size {value_dim}"
        ));
    }
    let sv = value_dim / n_v;
    let householder = metadata_u64(meta, "dory2.ssm.householder_count")
        .map(|v| v as usize)
        .unwrap_or(3);
    let conv_k = metadata_u64(meta, "dory2.ssm.conv_kernel")
        .map(|v| v as usize)
        .unwrap_or(4);
    let eps = meta
        .get("dory2.attention.layer_norm_rms_epsilon")
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    if n_cond == 0 || n_cond % 2 != 0 {
        return Err(format!(
            "loop condition width {n_cond} must be a positive even number"
        ));
    }
    if n_loops == 0 || n_loops > max_loops {
        return Err(format!("num_loops {n_loops} is outside 1..={max_loops}"));
    }
    if n_v % n_k != 0 {
        return Err(format!(
            "GDP value heads {n_v} are not a multiple of key groups {n_k}"
        ));
    }
    if n_heads % n_kv != 0 {
        return Err(format!(
            "head count {n_heads} is not a multiple of kv heads {n_kv}"
        ));
    }
    let key_dim = n_k * sk;
    let conv_dim = householder * value_dim + (householder + 1) * key_dim;
    Ok(Cfg {
        n_embd,
        n_ff,
        n_input,
        n_recurrent,
        n_output,
        n_loops,
        max_loops,
        n_cond,
        adapter_rank,
        input_mixing,
        last_loop,
        pattern,
        n_heads,
        n_kv,
        head_dim,
        n_v,
        sv,
        n_k,
        sk,
        householder,
        conv_k,
        eps,
        value_dim,
        key_dim,
        conv_dim,
    })
}

fn loops_override(
    override_loops: Option<usize>,
    file: usize,
    max_loops: usize,
) -> Result<usize, String> {
    match override_loops {
        Some(n) => {
            if n == 0 || n > max_loops {
                return Err(format!("--dory-loops={n} is outside 1..={max_loops}"));
            }
            Ok(n)
        }
        None => Ok(file),
    }
}

fn kv_override(override_mode: Option<crate::DoryKvMode>, file_mode: &str) -> Result<bool, String> {
    match override_mode {
        Some(crate::DoryKvMode::LastLoop) => Ok(true),
        Some(crate::DoryKvMode::PerLoop) => Ok(false),
        None => kv_mode_from_str(file_mode),
    }
}

fn kv_mode_from_str(mode: &str) -> Result<bool, String> {
    match mode {
        "last_loop" => Ok(true),
        "per_loop" => Ok(false),
        other => Err(format!(
            "dory2 KV mode {other:?} is neither last_loop nor per_loop"
        )),
    }
}

fn meta_bool(meta: &std::collections::BTreeMap<String, Value>, key: &str) -> Option<bool> {
    let v = meta.get(key)?;
    v.as_bool()
        .or_else(|| v.as_u64().map(|n| n != 0))
        .or_else(|| v.as_str().map(|s| s == "true" || s == "1"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loops_repeat_the_recurrent_block_and_share_attention_kv() {
        let layers = schedule(1, 2, 1, 2, "M*-M", true).unwrap();
        assert_eq!(layers.len(), 1 + 4 + 1);
        assert_eq!(layers[0].kind, Kind::Gdp);
        assert_eq!(layers[0].cond, None);
        assert_eq!(layers[1].physical, 1);
        assert_eq!(layers[1].kind, Kind::Attn);
        assert_eq!(layers[1].cond, Some(0));
        assert_eq!(layers[3].physical, 1);
        assert_eq!(layers[3].cond, Some(1));
        assert_eq!(layers[1].cache, layers[3].cache);
        assert_eq!(layers[5].physical, 3);
        assert_eq!(layers[5].cond, Some(1));
        let separate = schedule(1, 2, 1, 2, "M*-M", false).unwrap();
        assert_ne!(separate[1].cache, separate[3].cache);
    }

    #[test]
    fn condition_embed_is_two_sincos_halves() {
        let v = condition_embed(1.0, 0.5, 4);
        assert_eq!(v.len(), 8);
        // freq[0] = 1, so the first angle is 100 * value.
        assert!((v[0] - 100.0f32.cos()).abs() < 1e-5);
        assert!((v[2] - 100.0f32.sin()).abs() < 1e-5);
        assert!((v[4] - 50.0f32.cos()).abs() < 1e-5);
        let f1 = (-0.5f32 * 100.0f32.ln()).exp();
        assert!((v[1] - (f1 * 100.0).cos()).abs() < 1e-5);
        assert!((v[0] * v[0] + v[2] * v[2] - 1.0).abs() < 1e-5);
    }
}
