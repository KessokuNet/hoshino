//! Gemma 4: the Gemma transformer with a per-layer input embedding table, a
//! mixture of sliding-window and full-attention layers, and later layers that
//! read the KV cache of an earlier layer instead of projecting their own.
//!
//! Everything here is per token. The prompt is prefilled by stepping it, which
//! is slower than a batched chunk but keeps one code path for both phases; the
//! graph mirrors `src/models/gemma4.cpp` in llama.cpp, which is the reference
//! these weights were checked against.

use std::collections::HashMap;
use std::time::Instant;

use burn::tensor::Tensor;
use hoshino_gguf::GgufFile;
use hoshino_kernels::backend;

use crate::{GenReport, ModelArch, StopReason, Token};

type Buf = Tensor<1>;

/// Everything the model needs out of the GGUF metadata.
struct Cfg {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    vocab: usize,
    n_head: usize,
    n_kv: usize,
    n_embd_per_layer: usize,
    window: usize,
    kv_from: usize,
    eps: f32,
    softcap: f32,
    theta_full: f32,
    theta_swa: f32,
    hd_full: usize,
    hd_swa: usize,
    rot_full: usize,
    rot_swa: usize,
}

impl Cfg {
    fn read(gguf: &GgufFile) -> Result<Self, String> {
        let md = &gguf.metadata;
        let u = |key: &str| {
            hoshino_gguf::metadata_u64(md, key)
                .ok_or_else(|| format!("gemma4 GGUF is missing {key}"))
                .map(|v| v as usize)
        };
        let f = |key: &str| {
            hoshino_gguf::metadata_f32(md, key)
                .ok_or_else(|| format!("gemma4 GGUF is missing {key}"))
        };
        let n_layer = u("gemma4.block_count")?;
        let embd = gguf
            .tensor("token_embd.weight")
            .ok_or("gemma4 GGUF is missing token_embd.weight")?;
        Ok(Self {
            n_layer,
            n_embd: u("gemma4.embedding_length")?,
            n_ff: u("gemma4.feed_forward_length")?,
            vocab: embd.shape[1] as usize,
            n_head: u("gemma4.attention.head_count")?,
            n_kv: u("gemma4.attention.head_count_kv")?,
            n_embd_per_layer: hoshino_gguf::metadata_u64(
                md,
                "gemma4.embedding_length_per_layer_input",
            )
            .unwrap_or(0) as usize,
            window: hoshino_gguf::metadata_u64(md, "gemma4.attention.sliding_window").unwrap_or(512)
                as usize,
            kv_from: n_layer
                - hoshino_gguf::metadata_u64(md, "gemma4.attention.shared_kv_layers").unwrap_or(0)
                    as usize,
            eps: f("gemma4.attention.layer_norm_rms_epsilon")?,
            softcap: hoshino_gguf::metadata_f32(md, "gemma4.final_logit_softcapping")
                .unwrap_or(0.0),
            theta_full: f("gemma4.rope.freq_base")?,
            theta_swa: f("gemma4.rope.freq_base_swa")?,
            hd_full: u("gemma4.attention.key_length")?,
            hd_swa: hoshino_gguf::metadata_u64(md, "gemma4.attention.key_length_swa").unwrap_or(0)
                as usize,
            rot_full: u("gemma4.rope.dimension_count")?,
            rot_swa: hoshino_gguf::metadata_u64(md, "gemma4.rope.dimension_count_swa").unwrap_or(0)
                as usize,
        })
    }
}

/// One layer's attention shape and where its keys and values come from.
struct Layer {
    swa: bool,
    head_dim: usize,
    rope_dim: usize,
    theta: f32,
    /// Index of the layer whose KV cache this one reads; `kv_src == il` means it
    /// projects and stores its own.
    kv_src: usize,
}

struct Weight {
    handle: Buf,
    /// GGML quantisation kind, as the matvec kernels name it.
    kind: u32,
    in_dim: usize,
    /// Per-layer output scale, only for `layer_output_scale`.
    out_dim: usize,
}

/// A quantised embedding table that is read a row at a time from the file.
struct Table {
    offset: u64,
    kind: u32,
    width: usize,
    row_bytes: usize,
}

struct Buffers {
    x: Buf,
    norm: Buf,
    out: Buf,
    attn: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    gate: Buf,
    up: Buf,
    mid: Buf,
    ple: Buf,
    ple_model: Buf,
    ple_normed: Buf,
    ple_gate: Buf,
    logits: Buf,
    scores: Buf,
    qact: Buf,
    qscale: Buf,
}

pub struct Gemma4Arch {
    device: burn::tensor::Device,
    cfg: Cfg,
    layers: Vec<Layer>,
    file: Option<GgufFile>,
    weights: HashMap<String, Weight>,
    tok_table: Table,
    ple_table: Table,
    scales: Vec<Option<f32>>,
    freq_full: Buf,
    freq_swa: Buf,
    ple_norm: Buf,
    ones_head: Buf,
    ones_ple: Buf,
    b: Buffers,
    kv: Vec<Option<(Buf, Buf)>>,
    ctx: usize,
    eos_id: u32,
    bos: Option<u32>,
    kv_ops: usize,
    sampler_calls: usize,
}

impl Gemma4Arch {
    pub fn new(gguf: &GgufFile, eos_id: u32) -> Result<Self, String> {
        let cfg = Cfg::read(gguf)?;
        let pattern = hoshino_gguf::metadata_bool_array(
            &gguf.metadata,
            "gemma4.attention.sliding_window_pattern",
        )
        .ok_or("gemma4 GGUF is missing attention.sliding_window_pattern")?;
        if pattern.len() != cfg.n_layer {
            return Err(format!(
                "sliding_window_pattern has {} entries for {} layers",
                pattern.len(),
                cfg.n_layer
            ));
        }
        let empty = Table {
            offset: 0,
            kind: 0,
            width: 0,
            row_bytes: 0,
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (il, swa) in pattern.into_iter().enumerate() {
            let (head_dim, rope_dim, theta) = if swa {
                (cfg.hd_swa, cfg.rot_swa, cfg.theta_swa)
            } else {
                (cfg.hd_full, cfg.rot_full, cfg.theta_full)
            };
            let kv_src = if il < cfg.kv_from {
                il
            } else {
                cfg.kv_from - if swa { 2 } else { 1 }
            };
            layers.push(Layer {
                swa,
                head_dim,
                rope_dim,
                theta,
                kv_src,
            });
        }
        Ok(Self {
            device: backend::vulkan_device(),
            cfg,
            layers,
            file: None,
            weights: HashMap::new(),
            tok_table: Table {
                offset: 0,
                kind: 0,
                width: 0,
                row_bytes: 0,
            },
            ple_table: empty,
            scales: Vec::new(),
            freq_full: backend::upload_f32(&backend::vulkan_device(), &[1.0]),
            freq_swa: backend::upload_f32(&backend::vulkan_device(), &[1.0]),
            ple_norm: backend::upload_f32(&backend::vulkan_device(), &[1.0]),
            ones_head: backend::upload_f32(&backend::vulkan_device(), &[1.0]),
            ones_ple: backend::upload_f32(&backend::vulkan_device(), &[1.0]),
            b: Buffers {
                x: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                norm: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                out: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                attn: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                q: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                k: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                v: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                gate: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                up: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                mid: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                ple: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                ple_model: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                ple_normed: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                ple_gate: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                logits: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                scores: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                qact: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
                qscale: backend::upload_f32(&backend::vulkan_device(), &[0.0]),
            },
            kv: Vec::new(),
            ctx: 0,
            eos_id,
            bos: gguf.bos_id(),
            kv_ops: 0,
            sampler_calls: 0,
        })
    }

    /// Upload the weights and size every buffer. `ctx` is the number of
    /// positions the KV buffers hold.
    pub fn setup(&mut self, gguf: &GgufFile, ctx: usize) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_setup").entered();
        let device = self.device.clone();
        let cfg = &self.cfg;
        self.ctx = ctx.max(2);
        for t in &gguf.tensors {
            let handle = match t.kind {
                0 => {
                    let bytes = gguf.read_tensor_bytes_at(t)?;
                    backend::upload_f32(&device, &le_f32(&bytes))
                }
                30 => {
                    let bytes = gguf.read_tensor_bytes_at(t)?;
                    backend::upload_f32(&device, &bf16_to_f32(&bytes))
                }
                _ => {
                    let mut padded = gguf.read_tensor_bytes_at(t)?;
                    padded.extend_from_slice(&[0u8; 4]);
                    backend::upload_bytes(&device, &padded)
                }
            };
            let in_dim = t.shape[0] as usize;
            let out_dim = if t.shape.len() > 1 {
                t.shape[1] as usize
            } else {
                1
            };
            self.weights.insert(
                t.name.clone(),
                Weight {
                    handle,
                    kind: t.kind,
                    in_dim,
                    out_dim,
                },
            );
        }
        self.tok_table = self.table_for(gguf, "token_embd.weight")?;
        self.ple_table = self.table_for(gguf, "per_layer_token_embd.weight")?;
        self.file = Some(hoshino_gguf::open_gguf(&gguf.path)?);

        let n_layer = cfg.n_layer;
        let per_layer = cfg.n_embd_per_layer * n_layer;
        let n_head = cfg.n_head;
        let hd = cfg.hd_full.max(cfg.hd_swa);
        self.freq_full = self.weight("rope_freqs.weight")?.handle.clone();
        self.freq_swa = backend::upload_f32(&device, &vec![1.0; cfg.rot_swa / 2]);
        self.ones_head = backend::upload_f32(&device, &vec![1.0; hd]);
        self.ones_ple = backend::upload_f32(&device, &vec![1.0; cfg.n_embd_per_layer]);
        let mut norm = le_f32(
            &gguf.read_tensor_bytes_at(
                gguf.tensor("per_layer_proj_norm.weight")
                    .ok_or("gemma4 GGUF is missing per_layer_proj_norm.weight")?,
            )?,
        );
        let s = 1.0 / 2.0f32.sqrt();
        for v in norm.iter_mut() {
            *v *= s;
        }
        self.ple_norm = backend::upload_f32(&device, &norm);

        self.scales = (0..n_layer)
            .map(|il| {
                gguf.tensor(&format!("blk.{il}.layer_output_scale.weight"))
                    .and_then(|t| gguf.read_tensor_bytes_at(t).ok())
                    .and_then(|b| le_f32(&b).first().copied())
            })
            .collect();

        let max_q = n_head * hd;
        let max_kv = cfg.n_kv * hd;
        let max_in = cfg.n_embd.max(cfg.n_ff);
        self.b = Buffers {
            x: alloc(&device, cfg.n_embd),
            norm: alloc(&device, cfg.n_embd),
            out: alloc(&device, cfg.n_embd),
            attn: alloc(&device, max_q),
            q: alloc(&device, max_q),
            k: alloc(&device, max_kv),
            v: alloc(&device, max_kv),
            gate: alloc(&device, cfg.n_ff),
            up: alloc(&device, cfg.n_ff),
            mid: alloc(&device, cfg.n_ff),
            ple: alloc(&device, per_layer.max(1)),
            ple_model: alloc(&device, per_layer.max(1)),
            ple_normed: alloc(&device, per_layer.max(1)),
            ple_gate: alloc(&device, cfg.n_embd_per_layer.max(1)),
            logits: alloc(&device, cfg.vocab),
            scores: alloc(&device, n_head * self.ctx),
            qact: alloc(&device, max_in),
            qscale: alloc(&device, max_in / 32 + 2),
        };
        // The attention kernels index the cache token-major, so a layer's cache
        // is exactly as wide as the positions it serves.
        self.kv = (0..n_layer)
            .map(|il| {
                let layer = &self.layers[il];
                if layer.kv_src != il {
                    return None;
                }
                let elems = self.ctx * cfg.n_kv * layer.head_dim;
                Some((
                    backend::zero(alloc(&device, elems), elems),
                    backend::zero(alloc(&device, elems), elems),
                ))
            })
            .collect();
        Ok(())
    }

    fn table_for(&self, gguf: &GgufFile, name: &str) -> Result<Table, String> {
        let t = gguf
            .tensor(name)
            .ok_or_else(|| format!("gemma4 GGUF is missing {name}"))?;
        let width = t.shape[0] as usize;
        let row_bytes = hoshino_num::blocks::row_bytes(t.kind, width)
            .ok_or_else(|| format!("{name} has unsupported kind {}", t.kind))?;
        Ok(Table {
            offset: t.offset,
            kind: t.kind,
            width,
            row_bytes,
        })
    }

    fn weight(&self, name: &str) -> Result<&Weight, String> {
        self.weights
            .get(name)
            .ok_or_else(|| format!("gemma4 has no tensor named {name}"))
    }

    fn rms(&mut self, name: &str, x: Buf, out: Buf, rows: usize, dim: usize) -> Result<(), String> {
        let w = self.weight(name)?.handle.clone();
        backend::rms_norm_heads(x, w, out, rows, dim, dim, self.cfg.eps);
        Ok(())
    }

    /// Quantise `act` into the shared q8 pair, so several matrices can read it.
    fn quantize(&mut self, act: Buf, n: usize) {
        let (q, s) = backend::quantize_q8(act, self.b.qact.clone(), self.b.qscale.clone(), n);
        self.b.qact = q;
        self.b.qscale = s;
    }

    fn matvec_q(&mut self, name: &str, out: Buf, out_dim: usize) -> Result<(), String> {
        let w = self.weight(name)?;
        let (kind, handle, in_dim) = (w.kind, w.handle.clone(), w.in_dim);
        backend::matvec(
            kind,
            handle,
            self.b.qact.clone(),
            self.b.qscale.clone(),
            out,
            out_dim,
            in_dim,
        );
        Ok(())
    }

    fn matvec_named(
        &mut self,
        name: &str,
        act: Buf,
        out: Buf,
        out_dim: usize,
    ) -> Result<(), String> {
        let (kind, handle, in_dim) = {
            let w = self.weight(name)?;
            (w.kind, w.handle.clone(), w.in_dim)
        };
        // K-quants can dot f32 activations directly (`kq_fma` in infr), which
        // keeps the activation exact and measured 12-15% faster here than the
        // q8 pass; `HOSHINO_KQ_Q8` forces the old path for A/B work.
        if kq_f32(kind) && std::env::var("HOSHINO_KQ_Q8").is_err() {
            backend::matvec_f32_act(kind, handle, act, out, out_dim, in_dim);
            return Ok(());
        }
        self.quantize(act, in_dim);
        self.matvec_q(name, out, out_dim)
    }

    /// Project one matrix of `out_dim` rows onto a `in_dim` activation.
    fn dense(&mut self, name: &str, act: Buf, out: Buf) -> Result<(), String> {
        let w = self.weight(name)?;
        let (handle, in_dim, out_dim) = (w.handle.clone(), w.in_dim, w.out_dim);
        backend::matmul_f32(handle, act, out, out_dim, in_dim, 1);
        Ok(())
    }

    fn read_row(&self, table: &Table, tok: u32, out: &mut [f32]) -> Result<(), String> {
        let file = self
            .file
            .as_ref()
            .ok_or("gemma4 model has not been set up")?;
        let mut bytes = vec![0u8; table.row_bytes];
        let offset = table.offset + tok as u64 * table.row_bytes as u64;
        file.read_at(offset, &mut bytes)?;
        let row = hoshino_num::blocks::dequant_row(table.kind, &bytes, table.width)?;
        out.copy_from_slice(&row);
        Ok(())
    }

    fn embed(&mut self, tok: u32) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_embed").entered();
        let n = self.cfg.n_embd;
        let mut row = vec![0f32; n];
        self.read_row(&self.tok_table, tok, &mut row)?;
        let scale = (n as f32).sqrt();
        for v in row.iter_mut() {
            *v *= scale;
        }
        self.b.x = backend::write_f32_at(self.b.x.clone(), 0, &row);
        Ok(())
    }

    /// The gathered per-layer embedding plus the model's projection of the same
    /// token, which every layer then slices for itself.
    fn ple_inputs(&mut self, tok: u32) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_ple_inputs").entered();
        let per_layer = self.cfg.n_embd_per_layer * self.cfg.n_layer;
        if per_layer == 0 {
            return Ok(());
        }
        let width = self.cfg.n_embd_per_layer;
        let mut rows = vec![0f32; per_layer];
        self.read_row(&self.ple_table, tok, &mut rows)?;
        let scale = (width as f32 / 2.0).sqrt();
        for v in rows.iter_mut() {
            *v *= scale;
        }
        self.b.ple = backend::write_f32_at(self.b.ple.clone(), 0, &rows);
        self.dense(
            "per_layer_model_proj.weight",
            self.b.x.clone(),
            self.b.ple_model.clone(),
        )?;
        // llama.cpp folds 1/sqrt(n_embd) into the projection scale, so the
        // epsilon that belongs to it grows by the same factor.
        let eps = self.cfg.eps * self.cfg.n_embd as f32;
        backend::rms_norm_heads(
            self.b.ple_model.clone(),
            self.ple_norm.clone(),
            self.b.ple_normed.clone(),
            self.cfg.n_layer,
            width,
            width,
            eps,
        );
        backend::add_inplace(self.b.ple.clone(), self.b.ple_normed.clone(), per_layer);
        Ok(())
    }

    fn attention(&mut self, il: usize, pos: usize) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_attention", layer = il).entered();
        let (n_embd, eps) = (self.cfg.n_embd, self.cfg.eps);
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_kv;
        let layer = &self.layers[il];
        let (swa, hd, rope_dim, theta, src) = (
            layer.swa,
            layer.head_dim,
            layer.rope_dim,
            layer.theta,
            layer.kv_src,
        );
        let q_dim = n_head * hd;
        let kv_dim = n_kv * hd;

        self.rms(
            &format!("blk.{il}.attn_norm.weight"),
            self.b.x.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        self.matvec_named(
            &format!("blk.{il}.attn_q.weight"),
            self.b.norm.clone(),
            self.b.q.clone(),
            q_dim,
        )?;
        self.rms(
            &format!("blk.{il}.attn_q_norm.weight"),
            self.b.q.clone(),
            self.b.q.clone(),
            n_head,
            hd,
        )?;
        let freq = if swa {
            self.freq_swa.clone()
        } else {
            self.freq_full.clone()
        };
        backend::rope_half(
            self.b.q.clone(),
            freq.clone(),
            n_head,
            hd,
            rope_dim,
            pos,
            theta,
        );

        if src == il {
            self.matvec_named(
                &format!("blk.{il}.attn_k.weight"),
                self.b.norm.clone(),
                self.b.k.clone(),
                kv_dim,
            )?;
            self.matvec_named(
                &format!("blk.{il}.attn_v.weight"),
                self.b.norm.clone(),
                self.b.v.clone(),
                kv_dim,
            )?;
            self.rms(
                &format!("blk.{il}.attn_k_norm.weight"),
                self.b.k.clone(),
                self.b.k.clone(),
                n_kv,
                hd,
            )?;
            backend::rms_norm_heads(
                self.b.v.clone(),
                self.ones_head.clone(),
                self.b.v.clone(),
                n_kv,
                hd,
                hd,
                eps,
            );
            backend::rope_half(self.b.k.clone(), freq, n_kv, hd, rope_dim, pos, theta);
            if let Some((kc, vc)) = self.kv[il].clone() {
                let (kc, vc) = backend::kv_store(
                    self.b.k.clone(),
                    self.b.v.clone(),
                    kc,
                    vc,
                    pos,
                    n_kv,
                    hd,
                    self.ctx,
                );
                self.kv[il] = Some((kc, vc));
                self.kv_ops += 1;
            }
        }

        let (kcache, vcache) = self.kv[src]
            .clone()
            .ok_or_else(|| format!("gemma4 layer {il} reads {} which has no KV cache", src))?;
        let seq_len = pos + 1;
        let t0 = if swa {
            seq_len.saturating_sub(self.cfg.window)
        } else {
            0
        };
        backend::attn_scores(
            self.b.q.clone(),
            kcache,
            self.b.scores.clone(),
            n_head,
            n_kv,
            hd,
            seq_len,
            self.ctx,
            1.0,
            t0,
        );
        backend::attn_softmax(self.b.scores.clone(), n_head, seq_len, self.ctx, t0);
        backend::attn_output(
            self.b.scores.clone(),
            vcache,
            self.b.attn.clone(),
            n_head,
            n_kv,
            hd,
            seq_len,
            self.ctx,
            t0,
        );
        self.matvec_named(
            &format!("blk.{il}.attn_output.weight"),
            self.b.attn.clone(),
            self.b.out.clone(),
            n_embd,
        )?;
        self.rms(
            &format!("blk.{il}.post_attention_norm.weight"),
            self.b.out.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        backend::add_inplace(self.b.x.clone(), self.b.norm.clone(), n_embd);
        Ok(())
    }

    fn feed_forward(&mut self, il: usize) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_ffn", layer = il).entered();
        let (n_embd, n_ff) = (self.cfg.n_embd, self.cfg.n_ff);
        self.rms(
            &format!("blk.{il}.ffn_norm.weight"),
            self.b.x.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        self.matvec_named(
            &format!("blk.{il}.ffn_gate.weight"),
            self.b.norm.clone(),
            self.b.gate.clone(),
            n_ff,
        )?;
        self.matvec_named(
            &format!("blk.{il}.ffn_up.weight"),
            self.b.norm.clone(),
            self.b.up.clone(),
            n_ff,
        )?;
        backend::gelu_mul_into(
            self.b.gate.clone(),
            self.b.up.clone(),
            self.b.mid.clone(),
            n_ff,
        );
        self.matvec_named(
            &format!("blk.{il}.ffn_down.weight"),
            self.b.mid.clone(),
            self.b.out.clone(),
            n_embd,
        )?;
        self.rms(
            &format!("blk.{il}.post_ffw_norm.weight"),
            self.b.out.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        backend::add_inplace(self.b.x.clone(), self.b.norm.clone(), n_embd);
        Ok(())
    }

    fn per_layer_embedding(&mut self, il: usize) -> Result<(), String> {
        let width = self.cfg.n_embd_per_layer;
        if width == 0 {
            return Ok(());
        }
        let _span = tracing::trace_span!("gemma4_ple_layer", layer = il).entered();
        let n_embd = self.cfg.n_embd;
        self.dense(
            &format!("blk.{il}.inp_gate.weight"),
            self.b.x.clone(),
            self.b.ple_gate.clone(),
        )?;
        backend::gelu_mul_into(
            self.b.ple_gate.clone(),
            self.ones_ple.clone(),
            self.b.ple_gate.clone(),
            width,
        );
        backend::mul_slice(
            self.b.ple_gate.clone(),
            self.b.ple.clone(),
            self.b.ple_gate.clone(),
            width,
            il * width,
        );
        self.dense(
            &format!("blk.{il}.proj.weight"),
            self.b.ple_gate.clone(),
            self.b.out.clone(),
        )?;
        self.rms(
            &format!("blk.{il}.post_norm.weight"),
            self.b.out.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        backend::add_inplace(self.b.x.clone(), self.b.norm.clone(), n_embd);
        Ok(())
    }

    fn layer_scale(&mut self, il: usize) -> Result<(), String> {
        if let Some(f) = self.scales[il] {
            let n = self.cfg.n_embd;
            backend::scale_into(self.b.x.clone(), self.b.x.clone(), f, n);
        }
        Ok(())
    }

    fn head(&mut self) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_head").entered();
        let n_embd = self.cfg.n_embd;
        self.rms(
            "output_norm.weight",
            self.b.x.clone(),
            self.b.norm.clone(),
            1,
            n_embd,
        )?;
        let vocab = self.cfg.vocab;
        self.matvec_named(
            "token_embd.weight",
            self.b.norm.clone(),
            self.b.logits.clone(),
            vocab,
        )?;
        Ok(())
    }

    fn step(&mut self, tok: u32, pos: usize) -> Result<(), String> {
        let _span = tracing::trace_span!("gemma4_step", pos).entered();
        self.embed(tok)?;
        self.ple_inputs(tok)?;
        for il in 0..self.cfg.n_layer {
            self.attention(il, pos)?;
            self.feed_forward(il)?;
            self.per_layer_embedding(il)?;
            self.layer_scale(il)?;
        }
        self.head()
    }

    /// The final logits with the model's soft cap applied.
    fn logits(&self) -> Result<Vec<f32>, String> {
        let _span = tracing::trace_span!("gemma4_logits").entered();
        let mut logits = backend::read_f32(&self.b.logits, self.cfg.vocab)?;
        let cap = self.cfg.softcap;
        if cap > 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(logits)
    }

    fn pick(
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
        let mut logits = self.logits()?;
        if sampler.is_greedy() {
            return Ok((argmax(&logits), logits));
        }
        self.sampler_calls += 1;
        let raw = logits.clone();
        let tok = sampler.sample(&mut logits, history, self.eos_id);
        Ok((tok, raw))
    }
}

impl ModelArch for Gemma4Arch {
    fn name(&self) -> &'static str {
        "gemma4"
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
        let options = crate::GenerateOptions::greedy(max_tokens);
        self.generate_stream(prompt_ids, &options, quiet, &mut |_| true)
    }

    fn generate_stream(
        &mut self,
        prompt_ids: &[u32],
        options: &crate::GenerateOptions,
        quiet: bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<GenReport, String> {
        // Gemma reads a leading BOS it was trained with; without it the model
        // repeats the prompt's last token.
        let owned;
        let prompt_ids = match (self.bos, prompt_ids.first().copied()) {
            (Some(bos), Some(first)) if first != bos => {
                owned = std::iter::once(bos)
                    .chain(prompt_ids.iter().copied())
                    .collect::<Vec<u32>>();
                &owned[..]
            }
            _ => prompt_ids,
        };
        let prompt_len = prompt_ids.len();
        if prompt_len == 0 {
            return Err("gemma4 needs a non-empty prompt".into());
        }
        if prompt_len >= self.ctx {
            return Err(format!(
                "prompt is {prompt_len} tokens, the gemma4 KV buffers hold {}",
                self.ctx
            ));
        }
        if options.is_cancelled() {
            return Ok(GenReport::cancelled(prompt_len));
        }
        let mut sampler = crate::Sampler::new(options.sample.clone());
        let t0 = Instant::now();
        let mut progress = crate::progress::Progress::prefill(quiet, prompt_len);
        let mut prefilled = 0usize;
        let mut cancelled = false;
        for (pos, tok) in prompt_ids.iter().enumerate() {
            if options.is_cancelled() {
                cancelled = true;
                break;
            }
            self.step(*tok, pos)?;
            prefilled = pos + 1;
            progress.step(prefilled);
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if cancelled {
            return Ok(GenReport::cancelled(prompt_len));
        }
        progress.prefill_done(prefilled);

        let max_tokens = options.max_tokens;
        let mut generated: Vec<Token> = Vec::with_capacity(max_tokens);
        let mut history = prompt_ids.to_vec();
        let mut stop = StopReason::MaxTokens;
        let (mut last, raw) = self.pick(&mut sampler, &generated, &history, options)?;
        generated.push(Token::emitted(last, &raw, options.logprobs_top));
        history.push(last);
        if options.is_cancelled() || !on_token(last) {
            stop = StopReason::Cancelled;
        } else if last == self.eos_id && !options.sample.ignore_eos {
            stop = StopReason::Eos;
        }

        let mut decode_ms = 0.0;
        let mut steps = 0usize;
        let mut decode_progress = crate::progress::Progress::decode(quiet, max_tokens);
        for step in 0..max_tokens.saturating_sub(1) {
            if stop != StopReason::MaxTokens || options.is_cancelled() {
                if stop == StopReason::MaxTokens {
                    stop = StopReason::Cancelled;
                }
                break;
            }
            let pos = prompt_len + step;
            let t1 = Instant::now();
            self.step(last, pos)?;
            let (tok, raw) = self.pick(&mut sampler, &generated, &history, options)?;
            decode_ms += t1.elapsed().as_secs_f64() * 1000.0;
            steps += 1;
            generated.push(Token::emitted(tok, &raw, options.logprobs_top));
            history.push(tok);
            last = tok;
            decode_progress.step(generated.len());
            if tok == self.eos_id && !options.sample.ignore_eos {
                stop = StopReason::Eos;
                break;
            }
            if !on_token(tok) {
                stop = StopReason::Cancelled;
                break;
            }
        }
        if stop == StopReason::Cancelled {
            backend::sync();
        }
        decode_progress.decode_done(generated.len());
        let decode_ms_per_tok = if steps > 0 {
            decode_ms / steps as f64
        } else {
            0.0
        };
        let prefill_tok_s = if prefill_ms > 0.0 {
            prefilled as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        Ok(GenReport {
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
                kv_ops: self.kv_ops as u64,
                sampler_calls: self.sampler_calls as u64,
                ..Default::default()
            },
            vram_peak_mb: vram_used_mb(),
            stop_reason: stop,
            ..GenReport::new(prompt_len)
        })
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, v) in logits.iter().enumerate() {
        if *v > best_v {
            best_v = *v;
            best = i;
        }
    }
    best as u32
}

fn alloc(device: &burn::tensor::Device, n: usize) -> Buf {
    backend::alloc_f32(device, n.max(1))
}

/// Formats the f32-activation matvec covers.
fn kq_f32(kind: u32) -> bool {
    matches!(
        kind,
        hoshino_num::blocks::ggml::Q4_K
            | hoshino_num::blocks::ggml::Q5_K
            | hoshino_num::blocks::ggml::Q6_K
    )
}

fn le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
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

const _: () = ();
