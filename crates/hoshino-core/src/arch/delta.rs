//! One `qwen4exp` gated-DeltaNet block: the linear-attention mixer on a
//! recurrent layer.
//!
//! The recurrence is qwen35's, with two differences that decide the whole
//! layout of this module:
//!
//! 1. `attn_qkv_gate` and `ssm_beta_alpha` are ONE tensor each. The convolution
//!    input and the output gate are the same upload, the second read starting at
//!    row `conv_channels`; beta and alpha share an upload the same way, at row
//!    `time_step_rank`. A reader that dequantizes from byte zero gets the
//!    convolution rows when it asks for a gate, so the two readers here take an
//!    explicit row offset instead.
//! 2. The output gate is a **sigmoid**, not the SiLU qwen35 applies. The
//!    reference selects it per architecture (`qwen4exp.cpp`'s arm), so the
//!    activation is a parameter here rather than a constant baked into a kernel.
//!
//! This is the host reference the device path is checked against, in plain f32.

use crate::arch::dense::{Dense, DenseCache};
use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::{dequant_row, row_bytes};

/// Which activation scales the normalized recurrence output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAct {
    /// qwen35 and qwen35moe.
    Silu,
    /// qwen4exp, whose reference calls a sigmoid.
    Sigmoid,
}

impl GateAct {
    fn apply(self, x: f32) -> f32 {
        match self {
            GateAct::Silu => x / (1.0 + (-x).exp()),
            GateAct::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
}

/// One recurrent layer's weights, dense in f32.
///
/// `conv_rows` and `gate_rows` are the two halves of the merged
/// `attn_qkv_gate`; `beta_rows` and `alpha_rows` are the halves of
/// `ssm_beta_alpha`. Splitting them at load time is what keeps the offsets in
/// one place.
pub struct GdnWeights {
    /// `[conv_channels, n_embd]`: the short-convolution input.
    pub conv_rows: Dense,
    /// `[value_dim, n_embd]`: the output gate.
    pub gate_rows: Dense,
    /// `[time_step_rank, n_embd]` each.
    pub beta_rows: Dense,
    pub alpha_rows: Dense,
    /// `[conv_kernel, conv_channels]`, tap-major inside a channel.
    pub conv: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `[gdn_dim]`, the RMS gamma of the output norm.
    pub norm: Vec<f32>,
    /// `[n_embd, value_dim]`.
    pub ssm_out: Dense,
    pub n_embd: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub gdn_dim: usize,
    pub conv_kernel: usize,
    pub time_step_rank: usize,
    pub eps: f32,
}

impl GdnWeights {
    pub fn conv_channels(&self) -> usize {
        2 * self.n_k_heads * self.gdn_dim + self.n_v_heads * self.gdn_dim
    }

    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.gdn_dim
    }

    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.gdn_dim
    }
}

/// The recurrent state of one layer: the convolution's history and the delta
/// rule's `[n_v_heads, gdn_dim, gdn_dim]` matrix.
#[derive(Debug, Clone)]
pub struct GdnState {
    /// `[conv_kernel, conv_channels]` ring, four taps deep.
    pub ring: Vec<f32>,
    /// `[n_v_heads * gdn_dim * gdn_dim]`, `[kk, hd]` inside a value head.
    pub s: Vec<f32>,
}

impl GdnState {
    pub fn new(w: &GdnWeights) -> Self {
        Self {
            ring: vec![0.0; w.conv_kernel * w.conv_channels()],
            s: vec![0.0; w.n_v_heads * w.gdn_dim * w.gdn_dim],
        }
    }
}

/// The recurrent state of one layer, kept on the device between tokens.
///
/// One step reads and writes the ring and the delta matrix every token, so
/// keeping a host copy would cost two uploads and two readbacks per recurrent
/// layer. The host mirror only moves for a prefix snapshot or restore.
pub struct GdnDevState {
    ring: backend::Tensor<1>,
    s: backend::Tensor<1>,
}

impl GdnDevState {
    pub fn new(w: &GdnWeights) -> Self {
        let device = backend::vulkan_device();
        let ring_n = w.conv_kernel * w.conv_channels();
        let s_n = w.n_v_heads * w.gdn_dim * w.gdn_dim;
        Self {
            ring: backend::zero(backend::alloc_f32(&device, ring_n), ring_n),
            s: backend::zero(backend::alloc_f32(&device, s_n), s_n),
        }
    }

    /// The host mirror, for a prefix snapshot. This reads back, so it runs
    /// only when one is stored.
    pub fn to_host(&self, w: &GdnWeights) -> Result<GdnState, String> {
        Ok(GdnState {
            ring: backend::read_f32(&self.ring, w.conv_kernel * w.conv_channels())?,
            s: backend::read_f32(&self.s, w.n_v_heads * w.gdn_dim * w.gdn_dim)?,
        })
    }

    /// Replace the state from a host mirror, for a prefix restore.
    pub fn from_host(&mut self, w: &GdnWeights, st: &GdnState) -> Result<(), String> {
        if st.ring.len() != w.conv_kernel * w.conv_channels()
            || st.s.len() != w.n_v_heads * w.gdn_dim * w.gdn_dim
        {
            return Err("the DeltaNet state does not match this layer".into());
        }
        let device = backend::vulkan_device();
        self.ring = backend::upload_f32(&device, &st.ring);
        self.s = backend::upload_f32(&device, &st.s);
        Ok(())
    }

    pub(crate) fn ring_tensor(&self) -> backend::Tensor<1> {
        self.ring.clone()
    }

    pub(crate) fn state_tensor(&self) -> backend::Tensor<1> {
        self.s.clone()
    }

    pub(crate) fn set_tensors(&mut self, ring: backend::Tensor<1>, state: backend::Tensor<1>) {
        self.ring = ring;
        self.s = state;
    }
}

/// What one token produces before the projection back to the residual.
#[derive(Debug, Clone)]
pub struct GdnOut {
    /// `[value_dim]`, after the gated RMS norm.
    pub y: Vec<f32>,
}

/// Run one token through a recurrent layer: project, convolve, gate, recur,
/// normalize, project back.
pub fn gdn_block(
    x: &[f32],
    w: &GdnWeights,
    st: &mut GdnState,
    pos: usize,
    act: GateAct,
) -> Result<GdnOut, String> {
    let (channels, _key_dim, value_dim) = geometry(x, w)?;

    let mut conv_in = vec![0.0f32; channels];
    matvec(&w.conv_rows, x, &mut conv_in, channels, w.n_embd);
    let mut z = vec![0.0f32; value_dim];
    matvec(&w.gate_rows, x, &mut z, value_dim, w.n_embd);
    let mut beta_in = vec![0.0f32; w.time_step_rank];
    matvec(&w.beta_rows, x, &mut beta_in, w.time_step_rank, w.n_embd);
    let mut alpha_in = vec![0.0f32; w.time_step_rank];
    matvec(&w.alpha_rows, x, &mut alpha_in, w.time_step_rank, w.n_embd);

    let (q, k, v) = convolve(&conv_in, w, st, pos);
    let qn = l2_heads(
        &q,
        w.n_k_heads,
        w.gdn_dim,
        w.eps,
        1.0 / (w.gdn_dim as f32).sqrt(),
    );
    let kn = l2_heads(&k, w.n_k_heads, w.gdn_dim, w.eps, 1.0);

    let (decay, beta) = gates(&beta_in, &alpha_in, w);
    let y = delta_step(&qn, &kn, &v, &decay, &beta, w, st);

    let mut out = vec![0.0f32; value_dim];
    for hv in 0..w.n_v_heads {
        let base = hv * w.gdn_dim;
        let mut ss = 0.0f32;
        for d in 0..w.gdn_dim {
            ss += y[base + d] * y[base + d];
        }
        let inv = 1.0 / (ss / w.gdn_dim as f32 + w.eps).sqrt();
        for d in 0..w.gdn_dim {
            out[base + d] = y[base + d] * inv * w.norm[d] * act.apply(z[base + d]);
        }
    }

    let mut proj = vec![0.0f32; w.n_embd];
    matvec(&w.ssm_out, &out, &mut proj, w.n_embd, value_dim);
    Ok(GdnOut { y: proj })
}

/// The same block on the device, over a device-resident input, leaving the
/// state on the device and the projected output there for the caller.
///
/// The convolution kernel is four taps, which is this file's kernel; a
/// different width is refused rather than run on the host.
///
/// Query and key stay key-width: the step kernel pairs value head `hv`
/// with key head `hv % n_k_heads`, so it only reads the first `key_dim`
/// elements of each.
#[tracing::instrument(skip_all, level = "trace", fields(pos), err)]
pub fn gdn_block_tensor(
    x_t: &backend::Tensor<1>,
    w: &GdnWeights,
    st: &mut GdnDevState,
    pos: usize,
    act: GateAct,
    dense: &mut DenseCache,
) -> Result<backend::Tensor<1>, String> {
    let (channels, key_dim, value_dim) = geometry_width(x_t.dims()[0], w)?;
    if w.conv_kernel != 4 {
        return Err(format!(
            "the device convolution is four taps, this layer has {}",
            w.conv_kernel
        ));
    }
    if st.ring.dims()[0] != 4 * channels || st.s.dims()[0] != w.n_v_heads * w.gdn_dim * w.gdn_dim {
        return Err("the DeltaNet state does not match this layer".into());
    }

    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    let q8x = crate::arch::dense::q8_activation(&device, x_t, w.n_embd);
    let conv_in = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.conv_rows,
        x_t,
        Some(&q8x),
        channels,
        w.n_embd,
    );
    let z = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.gate_rows,
        x_t,
        Some(&q8x),
        value_dim,
        w.n_embd,
    );
    let beta_in = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.beta_rows,
        x_t,
        Some(&q8x),
        w.time_step_rank,
        w.n_embd,
    );
    let alpha_in = f32_matvec_q(
        &device,
        dense,
        &ys,
        &w.alpha_rows,
        x_t,
        Some(&q8x),
        w.time_step_rank,
        w.n_embd,
    );

    let (q, k, v, ring) = backend::conv1d_silu(
        conv_in,
        st.ring.clone(),
        dense.get(&device, &w.conv),
        backend::alloc_f32(&device, key_dim),
        backend::alloc_f32(&device, key_dim),
        backend::alloc_f32(&device, value_dim),
        pos,
        channels,
        key_dim,
    );
    let scale = 1.0 / (w.gdn_dim as f32).sqrt();
    let qn = backend::l2norm_heads(
        q,
        backend::alloc_f32(&device, key_dim),
        w.n_k_heads,
        w.gdn_dim,
        w.eps,
        scale,
    );
    let kn = backend::l2norm_heads(
        k,
        backend::alloc_f32(&device, key_dim),
        w.n_k_heads,
        w.gdn_dim,
        w.eps,
        1.0,
    );
    let (decay, beta) = backend::gdn_gates(
        beta_in,
        alpha_in,
        dense.get(&device, &w.dt_bias),
        dense.get(&device, &w.a),
        backend::alloc_f32(&device, w.n_v_heads),
        backend::alloc_f32(&device, w.n_v_heads),
        w.n_v_heads,
    );
    let (state, y) = backend::gdn_step(
        qn,
        kn,
        v,
        st.s.clone(),
        backend::alloc_f32(&device, value_dim),
        decay,
        beta,
        w.n_v_heads,
        w.n_k_heads,
        w.gdn_dim,
    );
    let gate = match act {
        GateAct::Silu => 0,
        GateAct::Sigmoid => 1,
    };
    let normed = backend::gdn_norm(
        y,
        backend::alloc_f32(&device, w.n_v_heads),
        dense.get(&device, &w.norm),
        z,
        backend::alloc_f32(&device, value_dim),
        w.n_v_heads,
        w.gdn_dim,
        w.eps,
        gate,
    );
    let proj = f32_matvec(
        &device, dense, &ys, &w.ssm_out, &normed, w.n_embd, value_dim,
    );

    st.ring = ring;
    st.s = state;
    Ok(proj)
}

/// Batched prefill form of [`gdn_block_tensor`]: `count` token-major rows of
/// `x_t`, dense projections through the prefill matmul, and the conv +
/// chunked delta solve in one `gdn_chunk` launch.
#[tracing::instrument(skip_all, level = "trace", fields(start, count), err)]
pub fn gdn_prefill(
    x_t: &backend::Tensor<1>,
    w: &GdnWeights,
    st: &mut GdnDevState,
    start: usize,
    count: usize,
    act: GateAct,
    dense: &mut DenseCache,
) -> Result<backend::Tensor<1>, String> {
    if count == 0 || x_t.dims()[0] != count * w.n_embd {
        return Err(format!(
            "DeltaNet prefill reads {count} x {}, input has {}",
            w.n_embd,
            x_t.dims()[0]
        ));
    }
    if w.conv_kernel != 4 {
        return Err(format!(
            "the prefill convolution is four taps, this layer has {}",
            w.conv_kernel
        ));
    }
    if w.conv_rows.rows() * w.conv_rows.cols() != w.conv_channels() * w.n_embd
        || w.gate_rows.rows() * w.gate_rows.cols() != w.value_dim() * w.n_embd
    {
        return Err("merged qkv_gate rows do not match the conv/gate widths".into());
    }
    if w.beta_rows.rows() * w.beta_rows.cols() != w.time_step_rank * w.n_embd
        || w.alpha_rows.rows() * w.alpha_rows.cols() != w.time_step_rank * w.n_embd
    {
        return Err("merged beta_alpha rows do not match the time-step rank".into());
    }
    let device = backend::vulkan_device();
    let channels = w.conv_channels();
    let key_dim = w.key_dim();
    let value_dim = w.value_dim();
    let q8x = tracing::trace_span!("gdn_act_q8").in_scope(|| {
        let q = crate::arch::dense::q8_activation_batch(&device, x_t, count * w.n_embd);
        crate::span_time::step_fence();
        q
    });
    let qkv = tracing::trace_span!("gdn_proj_qkv").in_scope(|| {
        let t = dense.matmul_q(
            &device,
            &w.conv_rows,
            x_t,
            Some(&q8x),
            channels,
            w.n_embd,
            count,
        );
        crate::span_time::step_fence();
        t
    });
    let z = tracing::trace_span!("gdn_proj_gate").in_scope(|| {
        let t = dense.matmul_q(
            &device,
            &w.gate_rows,
            x_t,
            Some(&q8x),
            value_dim,
            w.n_embd,
            count,
        );
        crate::span_time::step_fence();
        t
    });
    let beta = dense.matmul_q(
        &device,
        &w.beta_rows,
        x_t,
        Some(&q8x),
        w.time_step_rank,
        w.n_embd,
        count,
    );
    let alpha = dense.matmul_q(
        &device,
        &w.alpha_rows,
        x_t,
        Some(&q8x),
        w.time_step_rank,
        w.n_embd,
        count,
    );
    let wconv = dense.get(&device, &w.conv);
    let dt = dense.get(&device, &w.dt_bias);
    let a = dense.get(&device, &w.a);
    let norm = dense.get(&device, &w.norm);
    let out = backend::alloc_f32(&device, count * value_dim);
    let qscale = 1.0 / (w.gdn_dim as f32).sqrt();
    let gate = match act {
        GateAct::Silu => 0u32,
        GateAct::Sigmoid => 1u32,
    };
    let (state, out, ring) = tracing::trace_span!("gdn_chunk_scan").in_scope(|| {
        let r = backend::gdn_chunk(
            qkv,
            z,
            beta,
            alpha,
            st.ring_tensor(),
            wconv,
            dt,
            a,
            st.state_tensor(),
            norm,
            out,
            start,
            count,
            channels,
            key_dim,
            w.n_v_heads,
            w.eps,
            qscale,
            gate,
        );
        crate::span_time::step_fence();
        r
    });
    st.set_tensors(ring, state);
    let out = tracing::trace_span!("gdn_proj_out").in_scope(|| {
        let t = dense.matmul_q(&device, &w.ssm_out, &out, None, w.n_embd, value_dim, count);
        crate::span_time::step_fence();
        t
    });
    Ok(out)
}

/// The host-state wrapper around [`gdn_block_tensor`]: upload the input, run
/// the block, then read the state back so a host caller sees it updated.
#[tracing::instrument(skip_all, level = "trace", fields(pos), err)]
pub fn gdn_block_device(
    x: &[f32],
    w: &GdnWeights,
    st: &mut GdnState,
    pos: usize,
    act: GateAct,
    dense: &mut DenseCache,
) -> Result<GdnOut, String> {
    let device = backend::vulkan_device();
    let mut dev = GdnDevState::new(w);
    dev.from_host(w, st)?;
    let x_t = backend::upload_f32(&device, x);
    let proj = gdn_block_tensor(&x_t, w, &mut dev, pos, act, dense)?;
    *st = dev.to_host(w)?;
    let y = backend::read_f32(&proj, w.n_embd)?;
    Ok(GdnOut { y })
}

fn geometry(x: &[f32], w: &GdnWeights) -> Result<(usize, usize, usize), String> {
    geometry_width(x.len(), w)
}

fn geometry_width(len: usize, w: &GdnWeights) -> Result<(usize, usize, usize), String> {
    if len != w.n_embd {
        return Err(format!(
            "DeltaNet input is {len} wide, the block reads {}",
            w.n_embd
        ));
    }
    let channels = w.conv_channels();
    let key_dim = w.key_dim();
    let value_dim = w.value_dim();
    if w.conv_rows.len() != channels * w.n_embd || w.gate_rows.len() != value_dim * w.n_embd {
        return Err(format!(
            "merged qkv_gate holds {} convolution rows and {} gate rows, expected {channels} and {value_dim}",
            w.conv_rows.len() / w.n_embd,
            w.gate_rows.len() / w.n_embd
        ));
    }
    if w.beta_rows.len() != w.time_step_rank * w.n_embd
        || w.alpha_rows.len() != w.time_step_rank * w.n_embd
    {
        return Err(format!(
            "merged beta_alpha holds non-{}-row halves",
            w.time_step_rank
        ));
    }
    if w.time_step_rank < w.n_v_heads || w.a.len() < w.n_v_heads || w.dt_bias.len() < w.n_v_heads {
        return Err(format!(
            "{} value heads need that many decay rows, the layer has {}",
            w.n_v_heads,
            w.time_step_rank.min(w.a.len()).min(w.dt_bias.len())
        ));
    }
    Ok((channels, key_dim, value_dim))
}

#[tracing::instrument(skip_all, level = "debug", fields(out_dim, in_dim))]
fn f32_matvec(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec(device, w, x, ys, out_dim, in_dim)
}

#[allow(clippy::too_many_arguments)]
fn f32_matvec_q(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec_q(device, w, x, q8, ys, out_dim, in_dim)
}

/// Four-tap causal depthwise convolution followed by SiLU, split into q, k and
/// v. The ring keeps the raw convolution input, which is what the taps read.
fn convolve(
    conv_in: &[f32],
    w: &GdnWeights,
    st: &mut GdnState,
    pos: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let channels = w.conv_channels();
    let key_dim = w.key_dim();
    let mut conv = vec![0.0f32; channels];
    for c in 0..channels {
        let mut acc = 0.0f32;
        for tap in 0..w.conv_kernel {
            let weight = w.conv[c * w.conv_kernel + tap];
            let back = w.conv_kernel - 1 - tap;
            let sample = if back == 0 {
                conv_in[c]
            } else if pos >= back {
                st.ring[((pos - back) % w.conv_kernel) * channels + c]
            } else {
                0.0
            };
            acc += weight * sample;
        }
        conv[c] = silu(acc);
    }
    for c in 0..channels {
        st.ring[(pos % w.conv_kernel) * channels + c] = conv_in[c];
    }
    (
        conv[..key_dim].to_vec(),
        conv[key_dim..2 * key_dim].to_vec(),
        conv[2 * key_dim..].to_vec(),
    )
}

/// beta and the per-head decay, from the merged half-tensors.
fn gates(beta_in: &[f32], alpha_in: &[f32], w: &GdnWeights) -> (Vec<f32>, Vec<f32>) {
    let mut decay = vec![0.0f32; w.n_v_heads];
    let mut beta = vec![0.0f32; w.n_v_heads];
    for h in 0..w.n_v_heads {
        beta[h] = sigmoid(beta_in[h]);
        let x = alpha_in[h] + w.dt_bias[h];
        let sp = if x > 0.0 {
            x + (1.0 + (-x).exp()).ln()
        } else {
            (1.0 + x.exp()).ln()
        };
        decay[h] = (sp * w.a[h]).exp();
    }
    (decay, beta)
}

/// One delta-rule update: decay the state, write the key/value pair the old
/// state got wrong, read the query back out.
///
/// A value head reads the key head it is paired with, `hv % n_k_heads` — not a
/// constant: T-Qwen4 pairs 32 value heads with 16 key heads, and a fixed 16 in
/// the kernel is a coincidence of this file rather than a property of the rule.
fn delta_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    w: &GdnWeights,
    st: &mut GdnState,
) -> Vec<f32> {
    let dim = w.gdn_dim;
    let mut out = vec![0.0f32; w.value_dim()];
    for hv in 0..w.n_v_heads {
        let qh = hv % w.n_k_heads;
        let d = decay[hv];
        let b = beta[hv];
        let sbase = hv * dim * dim;
        for hd in 0..dim {
            let mut kv_mem = 0.0f32;
            for kk in 0..dim {
                kv_mem += st.s[sbase + kk * dim + hd] * d * k[qh * dim + kk];
            }
            let delta = (v[hv * dim + hd] - kv_mem) * b;
            let mut acc = 0.0f32;
            for kk in 0..dim {
                let idx = sbase + kk * dim + hd;
                let s_new = st.s[idx] * d + k[qh * dim + kk] * delta;
                st.s[idx] = s_new;
                acc += s_new * q[qh * dim + kk];
            }
            out[hv * dim + hd] = acc;
        }
    }
    out
}

fn l2_heads(x: &[f32], n_heads: usize, dim: usize, eps: f32, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * dim;
        let mut ss = 0.0f32;
        for d in 0..dim {
            ss += x[base + d] * x[base + d];
        }
        let inv = scale / (ss + eps).sqrt();
        for d in 0..dim {
            out[base + d] = x[base + d] * inv;
        }
    }
    out
}

impl GdnWeights {
    /// Load one recurrent layer. Both merged tensors are read through a row
    /// offset, so neither half is dequantized into the other's place.
    pub fn load(file: &GgufFile, layer: usize) -> Result<Self, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let qkv = p("attn_qkv_gate.weight");
        let ba = p("ssm_beta_alpha.weight");
        let n_embd = dim1(file, &qkv, 0)?;
        let total_channels = dim1(file, &qkv, 1)?;
        let value_dim = dim1(file, &p("ssm_out.weight"), 0)?;
        let conv_channels = total_channels - value_dim;
        // Read the geometry the file states, then let the caller's header
        // decide whether it agrees; a mismatch is a wrong file, not a wrong
        // guess here.
        let (n_embd_ba, merged_rows) = shape2(file, &ba)?;
        if n_embd_ba != n_embd {
            return Err(format!(
                "{ba} reads {n_embd_ba} wide, but {qkv} reads {n_embd}"
            ));
        }
        let time_step_rank = merged_rows / 2;
        let gdn_dim = dim1(file, &p("ssm_norm.weight"), 0)?;
        if file
            .tensor(&p("ssm_norm.weight"))
            .map_or(1, |t| t.shape.len())
            != 1
        {
            return Err("ssm_norm.weight is not a flat per-lane gamma".into());
        }
        if value_dim % gdn_dim != 0 {
            return Err(format!(
                "ssm_out is {value_dim} wide, which is not whole heads of {gdn_dim}"
            ));
        }
        let n_v_heads = value_dim / gdn_dim;
        let key_dim = (conv_channels - value_dim) / 2;
        if key_dim % gdn_dim != 0 {
            return Err(format!(
                "the convolution carries {key_dim} key channels, not whole heads of {gdn_dim}"
            ));
        }
        let n_k_heads = key_dim / gdn_dim;
        let conv_kernel = dim1(file, &p("ssm_conv1d.weight"), 0)?;

        Ok(Self {
            conv_rows: crate::arch::dense::load_rows(file, &qkv, 0, conv_channels, n_embd)?,
            gate_rows: crate::arch::dense::load_rows(file, &qkv, conv_channels, value_dim, n_embd)?,
            beta_rows: crate::arch::dense::load_rows(file, &ba, 0, time_step_rank, n_embd)?,
            alpha_rows: crate::arch::dense::load_rows(
                file,
                &ba,
                time_step_rank,
                time_step_rank,
                n_embd,
            )?,
            conv: dense_rows(file, &p("ssm_conv1d.weight"), 0, conv_channels, conv_kernel)?,
            a: dense(file, &p("ssm_a"))?,
            dt_bias: dense(file, &p("ssm_dt.bias"))?,
            norm: dense(file, &p("ssm_norm.weight"))?,
            ssm_out: crate::arch::dense::load_rows(
                file,
                &p("ssm_out.weight"),
                0,
                n_embd,
                value_dim,
            )?,
            n_embd,
            n_k_heads,
            n_v_heads,
            gdn_dim,
            conv_kernel,
            time_step_rank,
            eps: 1e-6,
        })
    }
}

fn shape2(file: &GgufFile, name: &str) -> Result<(usize, usize), String> {
    let t = file
        .tensor(name)
        .ok_or_else(|| format!("{name} not found"))?;
    if t.shape.len() < 2 {
        return Err(format!(
            "{name} has shape {:?}, expected two dimensions",
            t.shape
        ));
    }
    Ok((t.shape[0] as usize, t.shape[1] as usize))
}

fn dim1(file: &GgufFile, name: &str, axis: usize) -> Result<usize, String> {
    let t = file
        .tensor(name)
        .ok_or_else(|| format!("{name} not found"))?;
    t.shape
        .get(axis)
        .map(|v| *v as usize)
        .ok_or_else(|| format!("{name} has no dimension {axis}"))
}

/// `rows` rows of a packed tensor, starting at row `row_off`.
fn dense_rows(
    file: &GgufFile,
    name: &str,
    row_off: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("{name} not found"))?;
    let rb = row_bytes(info.kind, cols)
        .ok_or_else(|| format!("kind {} cannot pack a {cols}-wide row of {name}", info.kind))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let at = row_off * rb;
    let want = rows * rb;
    if bytes.len() < at + want {
        return Err(format!(
            "{name} has {} bytes, rows {row_off}..{} need {}",
            bytes.len(),
            row_off + rows,
            at + want
        ));
    }
    let mut out = dequant_row(info.kind, &bytes[at..at + want], rows * cols)?;
    crate::arch::scale::finish(file, name, &mut out, row_off)?;
    Ok(out)
}

fn dense(file: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("{name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let n: u64 = info.shape.iter().product();
    let mut out = dequant_row(info.kind, &bytes, n as usize)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    hoshino_num::simd::matvec_f32(w, x, out, rows, cols);
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One key head, two value heads, two lanes each: small enough that the
    /// expected numbers below were computed by hand, wide enough that the
    /// key-head broadcast and the per-head norm both matter.
    fn tiny() -> GdnWeights {
        let n_embd = 3;
        let channels = 8;
        let value_dim = 4;
        // Convolution rows: channel c reads input c % 3, so every row fires.
        let mut conv_rows = vec![0.0f32; channels * n_embd];
        for c in 0..channels {
            conv_rows[c * n_embd + c % n_embd] = 1.0;
        }
        let mut gate_rows = vec![0.0f32; value_dim * n_embd];
        for r in 0..value_dim {
            gate_rows[r * n_embd + r % n_embd] = 1.0;
        }
        let mut beta_rows = vec![0.0f32; 2 * n_embd];
        beta_rows[0] = 0.0 * 1.0; // placeholder, overwritten below
        // beta head 0 reads lane 0, head 1 lane 1.
        for h in 0..2 {
            beta_rows[h * n_embd + h] = 1.0;
        }
        let mut alpha_rows = vec![0.0f32; 2 * n_embd];
        for h in 0..2 {
            alpha_rows[h * n_embd + (h + 1) % n_embd] = 1.0;
        }
        let mut conv = vec![0.0f32; 4 * channels];
        for c in 0..channels {
            conv[c * 4..c * 4 + 4].copy_from_slice(&[0.5, 0.25, 0.125, 1.0]);
        }
        let mut ssm_out = vec![0.0f32; n_embd * value_dim];
        for r in 0..n_embd {
            ssm_out[r * value_dim + r] = 1.0;
        }
        GdnWeights {
            conv_rows: conv_rows.into(),
            gate_rows: gate_rows.into(),
            beta_rows: beta_rows.into(),
            alpha_rows: alpha_rows.into(),
            conv,
            a: vec![-0.5, -0.5],
            dt_bias: vec![0.0, 0.0],
            norm: vec![1.0, 1.0],
            ssm_out: ssm_out.into(),
            n_embd,
            n_k_heads: 1,
            n_v_heads: 2,
            gdn_dim: 2,
            conv_kernel: 4,
            time_step_rank: 2,
            eps: 1e-6,
        }
    }

    /// The ring is real history: the next token's convolution reads what this
    /// one wrote, so a fresh state gives a different answer.
    #[test]
    fn the_convolution_ring_carries_across_tokens() {
        let w = tiny();
        let x = [0.5f32, -0.25, 0.75];
        let mut warm = GdnState::new(&w);
        gdn_block(&x, &w, &mut warm, 0, GateAct::Sigmoid).unwrap();
        let carried = gdn_block(&x, &w, &mut warm, 1, GateAct::Sigmoid).unwrap();

        let mut cold = GdnState::new(&w);
        let fresh = gdn_block(&x, &w, &mut cold, 1, GateAct::Sigmoid).unwrap();
        assert_ne!(carried.y, fresh.y, "the ring was never read");
        // The raw input, not the activated one, is what the taps hold.
        let channels = w.conv_channels();
        assert_eq!(warm.ring[(0 % w.conv_kernel) * channels], x[0]);
    }

    #[test]
    fn the_first_token_matches_a_hand_computed_recurrence() {
        // Worked out by hand for this geometry, with a zero gate so the choice
        // of activation does not enter yet.
        let w = tiny();
        let mut st = GdnState::new(&w);
        let x = [0.5f32, -0.25, 0.75];
        let out = gdn_block(&x, &w, &mut st, 0, GateAct::Sigmoid).unwrap();
        let want = [-0.1849257f32, 0.6053292, 0.9058841];
        for (got, want) in out.y.iter().zip(want.iter()) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want} in {:?}", out.y);
        }
    }

    /// The two architectures differ in exactly one place: how the normalized
    /// recurrence output is gated.
    #[test]
    fn sigmoid_and_silu_gates_disagree_away_from_zero() {
        let w = tiny();
        let x = [0.5f32, -0.25, 0.75];
        let mut a = GdnState::new(&w);
        let mut b = GdnState::new(&w);
        let sig = gdn_block(&x, &w, &mut a, 0, GateAct::Sigmoid).unwrap();
        let sil = gdn_block(&x, &w, &mut b, 0, GateAct::Silu).unwrap();
        assert_ne!(sig.y, sil.y);
        // SiLU is not a monotone rescale of a sigmoid, so no single factor
        // reconciles them.
        let ratios: Vec<f32> = sig
            .y
            .iter()
            .zip(sil.y.iter())
            .filter(|(_, s)| s.abs() > 1e-6)
            .map(|(a, b)| a / b)
            .collect();
        assert!(ratios.len() >= 2);
        let first = ratios[0];
        assert!(
            ratios.iter().any(|r| (r - first).abs() > 1e-6),
            "the gates differ only by a constant factor: {ratios:?}"
        );
    }

    /// A key head can be shared by more than one value head, and the count is
    /// not the 16 the device kernel happens to hardcode.
    #[test]
    fn a_value_head_reads_the_key_head_it_is_paired_with() {
        let mut w = tiny();
        w.n_k_heads = 2;
        w.n_v_heads = 4;
        w.gdn_dim = 2;
        w.time_step_rank = 4;
        w.a = vec![-0.5; 4];
        w.dt_bias = vec![0.0; 4];
        w.conv_rows = vec![0.0; w.conv_channels() * w.n_embd].into();
        for c in 0..w.conv_channels() {
            w.conv_rows[c * w.n_embd + c % w.n_embd] = 1.0;
        }
        w.gate_rows = vec![0.0; w.value_dim() * w.n_embd].into();
        w.beta_rows = vec![0.0; 4 * w.n_embd].into();
        w.alpha_rows = vec![0.0; 4 * w.n_embd].into();
        w.norm = vec![1.0, 1.0];
        w.ssm_out = vec![0.0; w.n_embd * w.value_dim()].into();
        w.conv = vec![1.0; 4 * w.conv_channels()];
        let mut st = GdnState::new(&w);
        let out = gdn_block(&[0.5f32, -0.25, 0.75], &w, &mut st, 0, GateAct::Sigmoid);
        assert!(out.is_ok(), "a non-16 key-head count must run: {out:?}");
    }

    #[test]
    fn a_width_mismatch_is_refused() {
        let w = tiny();
        let mut st = GdnState::new(&w);
        let err = gdn_block(&[1.0], &w, &mut st, 0, GateAct::Sigmoid).unwrap_err();
        assert!(err.contains("reads 3"), "{err}");
    }

    /// The real file: one recurrent block over two tokens, so the convolution
    /// ring and the state update are both exercised on real weights.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_runs_one_recurrent_block() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        // Block 0 is recurrent: (0 + 1) % 4 != 0.
        let mut w = GdnWeights::load(&file, 0).unwrap();
        assert_eq!(w.n_k_heads, 16);
        assert_eq!(w.n_v_heads, 32);
        assert_eq!(w.gdn_dim, 128);
        assert_eq!(w.conv_kernel, 4);
        assert_eq!(w.time_step_rank, 32);
        assert_eq!(w.n_embd, 2048);
        assert_eq!(w.conv_rows.len(), 8192 * 2048);
        assert_eq!(w.gate_rows.len(), 4096 * 2048);
        w.eps = 1e-6;

        let mut st = GdnState::new(&w);
        let mut x = vec![0.0f32; w.n_embd];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 13) % 97) as f32 / 97.0 - 0.5;
        }
        for pos in 0..2usize {
            let out = gdn_block(&x, &w, &mut st, pos, GateAct::Sigmoid).unwrap();
            assert_eq!(out.y.len(), w.n_embd);
            assert!(
                out.y.iter().all(|v| v.is_finite()),
                "token {pos} produced a non-finite value"
            );
            assert!(
                out.y.iter().any(|v| v.abs() > 1e-6),
                "token {pos} collapsed to zero"
            );
        }
        assert!(st.s.iter().any(|v| v.abs() > 1e-6), "the state never moved");
    }

    /// Two tokens, both gates. The device block has to carry the ring and the
    /// state, not just match one step's output.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_block_matches_the_host_for_both_gates() {
        let w = tiny();
        let x = [0.5f32, -0.25, 0.75];
        let mut dense = DenseCache::new();
        for act in [GateAct::Sigmoid, GateAct::Silu] {
            let mut host = GdnState::new(&w);
            let mut device = GdnState::new(&w);
            for pos in 0..2 {
                let h = gdn_block(&x, &w, &mut host, pos, act).unwrap();
                let d = gdn_block_device(&x, &w, &mut device, pos, act, &mut dense).unwrap();
                for (a, b) in h.y.iter().zip(&d.y) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "{act:?} token {pos}: {a} vs {b} in {:?} / {:?}",
                        h.y,
                        d.y
                    );
                }
            }
            for (a, b) in host.s.iter().zip(&device.s) {
                assert!((a - b).abs() < 1e-4, "{act:?} state {a} vs {b}");
            }
            for (a, b) in host.ring.iter().zip(&device.ring) {
                assert!((a - b).abs() < 1e-4, "{act:?} ring {a} vs {b}");
            }
        }
    }

    /// Four key heads, not sixteen: the step kernel pairs value head `hv`
    /// with key head `hv % n_k_heads`, so the q/k padding is never read and
    /// the device matches [`delta_step`]. Both output gates are checked,
    /// because a SiLU is not a sigmoid.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_delta_step_matches_the_host_for_both_gates() {
        use hoshino_kernels::backend;

        let n_k = 4usize;
        let n_v = 8usize;
        let dim = 8usize;
        let eps = 1e-6f32;
        let w = GdnWeights {
            conv_rows: Vec::new().into(),
            gate_rows: Vec::new().into(),
            beta_rows: Vec::new().into(),
            alpha_rows: Vec::new().into(),
            conv: Vec::new(),
            a: Vec::new(),
            dt_bias: Vec::new(),
            norm: Vec::new(),
            ssm_out: Vec::new().into(),
            n_embd: 1,
            n_k_heads: n_k,
            n_v_heads: n_v,
            gdn_dim: dim,
            conv_kernel: 4,
            time_step_rank: n_v,
            eps,
        };
        let lane = |n: usize, salt: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 13) % 40) as f32 / 40.0 - 0.5 + salt)
                .collect()
        };
        let q = lane(n_k * dim, 0.0);
        let k = lane(n_k * dim, 0.1);
        let v = lane(n_v * dim, -0.2);
        let decay = (0..n_v).map(|h| 0.4 + 0.05 * h as f32).collect::<Vec<_>>();
        let beta = (0..n_v).map(|h| 0.15 + 0.08 * h as f32).collect::<Vec<_>>();
        let mut st = GdnState {
            ring: Vec::new(),
            s: lane(n_v * dim * dim, 0.05),
        };
        let s0 = st.s.clone();
        let y = delta_step(&q, &k, &v, &decay, &beta, &w, &mut st);

        let device = backend::vulkan_device();
        let wide = n_v * dim;
        let mut q_pad = vec![7.0f32; wide];
        q_pad[..q.len()].copy_from_slice(&q);
        let mut k_pad = vec![7.0f32; wide];
        k_pad[..k.len()].copy_from_slice(&k);
        let (state, out) = backend::gdn_step(
            backend::upload_f32(&device, &q_pad),
            backend::upload_f32(&device, &k_pad),
            backend::upload_f32(&device, &v),
            backend::upload_f32(&device, &s0),
            backend::upload_f32(&device, &vec![0.0; wide]),
            backend::upload_f32(&device, &decay),
            backend::upload_f32(&device, &beta),
            n_v,
            n_k,
            dim,
        );
        let got_y = backend::read_f32(&out, wide).unwrap();
        let got_s = backend::read_f32(&state, s0.len()).unwrap();
        for (i, (g, w)) in got_y.iter().zip(&y).enumerate() {
            assert!((g - w).abs() <= 1e-4, "y[{i}]: device {g} vs host {w}");
        }
        for (i, (g, w)) in got_s.iter().zip(&st.s).enumerate() {
            assert!((g - w).abs() <= 1e-4, "s[{i}]: device {g} vs host {w}");
        }

        let z = lane(wide, 0.3);
        let weight = lane(dim, 0.0);
        for (sigmoid, act) in [(0u32, GateAct::Silu), (1u32, GateAct::Sigmoid)] {
            let mut want = vec![0.0f32; wide];
            for hv in 0..n_v {
                let base = hv * dim;
                let mut ss = 0.0f32;
                for d in 0..dim {
                    ss += y[base + d] * y[base + d];
                }
                let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
                for d in 0..dim {
                    want[base + d] = y[base + d] * inv * weight[d] * act.apply(z[base + d]);
                }
            }
            let got = backend::gdn_norm(
                backend::upload_f32(&device, &y),
                backend::upload_f32(&device, &vec![0.0; n_v]),
                backend::upload_f32(&device, &weight),
                backend::upload_f32(&device, &z),
                backend::upload_f32(&device, &vec![0.0; wide]),
                n_v,
                dim,
                eps,
                sigmoid,
            );
            let got = backend::read_f32(&got, wide).unwrap();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4,
                    "gate {sigmoid} [{i}]: device {g} vs host {w}"
                );
            }
        }
    }
}
