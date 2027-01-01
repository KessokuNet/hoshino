//! SwiGLU. Vulkan launches the existing cube kernel; Flex has no cube runtime.

use burn::backend::{Dispatch, Flex, TensorMetadata, backend_extension, tensor::FloatTensor};
use burn::tensor::DType;
pub use burn::tensor::Tensor;
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use hoshino_num::QuantFormat;

use crate::Ops;

/// Packed-weight id. Fusion scalars are primitives, not [`QuantFormat`].
fn format(kind: u32) -> QuantFormat {
    QuantFormat::from_kind(kind).unwrap_or(QuantFormat::F32)
}

#[allow(clippy::too_many_arguments)]
#[backend_extension(Cube, Flex)]
pub trait Backend: burn::backend::Backend {
    /// Output matches `gate`. Fusion defers this; the cube impl runs the kernel.
    #[fusion(dtype = gate, shape = gate)]
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self> {
        let activated = Self::float_mul(gate.clone(), Self::sigmoid(gate));
        Self::float_mul(activated, up)
    }

    /// Writes the first `n` elements into `out`. Prefill buffers are longer than the live prefix.
    #[fusion(dtype = out, shape = out)]
    fn swiglu_into(
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (gate, up, out, n);
        unimplemented!("swiglu_into runs on the cube backend")
    }

    /// `out = gelu(gate) * up`, the Gemma feed-forward activation.
    #[fusion(dtype = out, shape = out)]
    fn gelu_mul_into(
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (gate, up, out, n);
        unimplemented!("gelu_mul_into runs on the cube backend")
    }

    /// Interleaved RoPE weighted by the model's per-pair frequency factors.
    #[fusion(dtype = x, shape = x)]
    fn rope_norm(
        x: FloatTensor<Self>,
        freq: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, freq, n_heads, head_dim, rope_dim, pos, theta);
        unimplemented!("rope_norm runs on the cube backend")
    }

    /// Half-split RoPE (`p` turns with `p + rope_dim/2`), weighted by the model's
    /// per-pair frequency factors.
    #[fusion(dtype = x, shape = x)]
    fn rope_half(
        x: FloatTensor<Self>,
        freq: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, freq, n_heads, head_dim, rope_dim, pos, theta);
        unimplemented!("rope_half runs on the cube backend")
    }

    /// `out = x * factor` over the first `n` elements.
    #[fusion(dtype = out, shape = out)]
    fn scale_into(
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        factor: f32,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (x, out, factor, n);
        unimplemented!("scale_into runs on the cube backend")
    }

    /// `out = x * table[offset .. offset + n]`.
    #[fusion(dtype = out, shape = out)]
    fn mul_slice(
        x: FloatTensor<Self>,
        table: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
        offset: usize,
    ) -> FloatTensor<Self> {
        let _ = (x, table, out, n, offset);
        unimplemented!("mul_slice runs on the cube backend")
    }

    /// Writes `n` zeros. The buffer is already the output, so fusion keeps its shape.
    #[fusion(dtype = out, shape = out)]
    fn zero(out: FloatTensor<Self>, n: usize) -> FloatTensor<Self> {
        let _ = (out, n);
        unimplemented!("zero runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn add_inplace(
        out: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (out, delta, n);
        unimplemented!("add_inplace runs on the cube backend")
    }

    #[fusion(meta = |logits, sel, wt, n, k| {
        let _ = (logits, sel, wt, n, k);
        (
            burn::backend::fusion::custom::TensorSpec::new(sel.shape.clone(), sel.dtype),
            burn::backend::fusion::custom::TensorSpec::new(wt.shape.clone(), wt.dtype),
        )
    })]
    fn routed_topk(
        logits: FloatTensor<Self>,
        sel: FloatTensor<Self>,
        wt: FloatTensor<Self>,
        n: usize,
        k: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (logits, sel, wt, n, k);
        unimplemented!("routed_topk runs on the cube backend")
    }

    #[fusion(dtype = acc, shape = acc)]
    fn axpy(
        acc: FloatTensor<Self>,
        src: FloatTensor<Self>,
        weight: f32,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (acc, src, weight, n);
        unimplemented!("axpy runs on the cube backend")
    }

    #[fusion(dtype = acc, shape = acc)]
    fn axpy_rows(
        acc: FloatTensor<Self>,
        src: FloatTensor<Self>,
        weights: FloatTensor<Self>,
        n_exp: usize,
        rows: usize,
    ) -> FloatTensor<Self> {
        let _ = (acc, src, weights, n_exp, rows);
        unimplemented!("axpy_rows runs on the cube backend")
    }

    #[fusion(dtype = routed, shape = routed)]
    fn gated_add(
        routed: FloatTensor<Self>,
        shared: FloatTensor<Self>,
        glyph: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (routed, shared, glyph, n);
        unimplemented!("gated_add runs on the cube backend")
    }

    #[fusion(dtype = dst, shape = dst)]
    fn copy_f32(
        src: FloatTensor<Self>,
        src_off: usize,
        dst: FloatTensor<Self>,
        dst_off: usize,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (src, src_off, dst, dst_off, n);
        unimplemented!("copy_f32 runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn rms_norm_heads(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        eps: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, w, out, n_heads, dim, in_stride, eps);
        unimplemented!("rms_norm_heads runs on the cube backend")
    }

    #[fusion(dtype = x, shape = x)]
    fn hc_rms_norm(
        x: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        out: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        eps: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, norm, out, hc, ne, eps);
        unimplemented!("hc_rms_norm runs on the cube backend")
    }

    #[fusion(meta = |x, norm, out, y, ys, hc, ne, eps| {
        let _ = (x, norm, hc, ne, eps);
        (
            burn::backend::fusion::custom::TensorSpec::new(out.shape.clone(), out.dtype),
            burn::backend::fusion::custom::TensorSpec::new(y.shape.clone(), y.dtype),
            burn::backend::fusion::custom::TensorSpec::new(ys.shape.clone(), ys.dtype),
        )
    })]
    fn hc_rms_norm_q8(
        x: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        out: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (x, norm, out, y, ys, hc, ne, eps);
        unimplemented!("hc_rms_norm_q8 runs on the cube backend")
    }

    #[fusion(dtype = buf, shape = buf)]
    fn hc_lo_act(buf: FloatTensor<Self>, scale: f32, n: usize) -> FloatTensor<Self> {
        let _ = (buf, scale, n);
        unimplemented!("hc_lo_act runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn hc_gate_sum(
        xn: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        out: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        let _ = (xn, gate, out, hc, ne, scale);
        unimplemented!("hc_gate_sum runs on the cube backend")
    }

    #[fusion(dtype = res, shape = res)]
    fn hc_combine(
        res: FloatTensor<Self>,
        sub: FloatTensor<Self>,
        inject: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) -> FloatTensor<Self> {
        let _ = (res, sub, inject, hc, ne, inv_hc);
        unimplemented!("hc_combine runs on the cube backend")
    }

    #[fusion(dtype = x, shape = x)]
    fn hadamard(
        x: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        rows: usize,
        width: usize,
        block: usize,
        signs_after: u32,
    ) -> FloatTensor<Self> {
        let _ = (x, signs, rows, width, block, signs_after);
        unimplemented!("hadamard runs on the cube backend")
    }

    #[fusion(dtype = x, shape = x)]
    fn rope_apply(
        x: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, n_heads, head_dim, rope_dim, pos, freq_base);
        unimplemented!("rope_apply runs on the cube backend")
    }

    #[fusion(dtype = x, shape = x)]
    fn rope_tail_apply(
        x: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, n_heads, head_dim, rope_dim, pos, freq_base);
        unimplemented!("rope_tail_apply runs on the cube backend")
    }

    #[fusion(dtype = ids, shape = ids)]
    fn set_id(ids: FloatTensor<Self>, ids_len: usize, pos: usize, val: u32) -> FloatTensor<Self> {
        let _ = (ids, ids_len, pos, val);
        unimplemented!("set_id runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn head_gather_scale(
        lo: FloatTensor<Self>,
        hi: FloatTensor<Self>,
        perm: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        out: FloatTensor<Self>,
        lo_rows: usize,
        n_vocab: usize,
    ) -> FloatTensor<Self> {
        let _ = (lo, hi, perm, scale, out, lo_rows, n_vocab);
        unimplemented!("head_gather_scale runs on the cube backend")
    }

    #[fusion(dtype = tok, shape = tok)]
    fn argmax(
        logits: FloatTensor<Self>,
        vals: FloatTensor<Self>,
        idxs: FloatTensor<Self>,
        tok: FloatTensor<Self>,
        n: usize,
        chunks: usize,
    ) -> FloatTensor<Self> {
        let _ = (logits, vals, idxs, tok, n, chunks);
        unimplemented!("argmax runs on the cube backend")
    }

    /// `q` and `scale` are the buffers the kernel writes. Both stay live for the matvec.
    #[fusion(meta = |x, q, scale, n| {
        let _ = (x, n);
        (
            burn::backend::fusion::custom::TensorSpec::new(q.shape.clone(), q.dtype),
            burn::backend::fusion::custom::TensorSpec::new(scale.shape.clone(), scale.dtype),
        )
    })]
    fn quantize_q8(
        x: FloatTensor<Self>,
        q: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        n: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (x, q, scale, n);
        unimplemented!("quantize_q8 runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn dequant_q8(
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        let _ = (y, ys, out, n);
        unimplemented!("dequant_q8 runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matvec(
        kind: u32,
        w: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (kind, w, y, ys, out, out_dim, in_dim);
        unimplemented!("matvec runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matvec_f32_act(
        kind: u32,
        w: FloatTensor<Self>,
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (kind, w, x, out, out_dim, in_dim);
        unimplemented!("matvec_f32_act runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matvec_scaled(
        kind: u32,
        w: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            kind,
            w,
            scale,
            scale_len,
            scale_base1,
            y,
            ys,
            out,
            out_dim,
            in_dim,
        );
        unimplemented!("matvec_scaled runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matvec_iq_slots(
        kind: u32,
        w: FloatTensor<Self>,
        slots: FloatTensor<Self>,
        slot_bytes: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        act_stride: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            kind, w, slots, slot_bytes, y, ys, out, n_experts, out_dim, in_dim, act_stride,
        );
        unimplemented!("matvec_iq_slots runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matmul(
        kind: u32,
        w: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        let _ = (kind, w, y, ys, out, out_dim, in_dim, m);
        unimplemented!("matmul runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matmul_scaled(
        kind: u32,
        w: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            kind,
            w,
            scale,
            scale_len,
            scale_base1,
            y,
            ys,
            out,
            out_dim,
            in_dim,
            m,
        );
        unimplemented!("matmul_scaled runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn matmul_eq_grouped(
        kind: u32,
        w: FloatTensor<Self>,
        w_words: usize,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        pairs: FloatTensor<Self>,
        pairs_len: usize,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        pair_start: usize,
        n_tokens: usize,
        m_pairs: usize,
        w_base: usize,
        by_pair: u32,
        n_used: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            kind,
            w,
            w_words,
            scale,
            scale_len,
            scale_base1,
            y,
            ys,
            pairs,
            pairs_len,
            out,
            out_dim,
            in_dim,
            pair_start,
            n_tokens,
            m_pairs,
            w_base,
            by_pair,
            n_used,
        );
        unimplemented!("matmul_eq_grouped runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn kq_fma(
        kind: u32,
        w: FloatTensor<Self>,
        a: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        let _ = (kind, w, a, out, out_dim, in_dim, m);
        unimplemented!("kq_fma runs on the cube backend")
    }

    #[fusion(meta = |k, v, kcache, vcache, pos, n_kv, head_dim, ctx| {
        let _ = (k, v, pos, n_kv, head_dim, ctx);
        (
            burn::backend::fusion::custom::TensorSpec::new(kcache.shape.clone(), kcache.dtype),
            burn::backend::fusion::custom::TensorSpec::new(vcache.shape.clone(), vcache.dtype),
        )
    })]
    fn kv_store(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        pos: usize,
        n_kv: usize,
        head_dim: usize,
        ctx: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (k, v, kcache, vcache, pos, n_kv, head_dim, ctx);
        unimplemented!("kv_store runs on the cube backend")
    }

    #[fusion(dtype = scores, shape = scores)]
    fn attn_scores(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            q, kcache, scores, n_heads, n_kv, head_dim, seq_len, ctx, scale, t0,
        );
        unimplemented!("attn_scores runs on the cube backend")
    }

    #[fusion(dtype = scores, shape = scores)]
    fn attn_softmax(
        scores: FloatTensor<Self>,
        n_heads: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) -> FloatTensor<Self> {
        let _ = (scores, n_heads, seq_len, ctx, t0);
        unimplemented!("attn_softmax runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn attn_output(
        scores: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            scores, vcache, out, n_heads, n_kv, head_dim, seq_len, ctx, t0,
        );
        unimplemented!("attn_output runs on the cube backend")
    }

    #[fusion(dtype = scores, shape = scores)]
    fn attn_scores_paged(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        table: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
        block_tokens: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            q,
            kcache,
            scores,
            table,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
            block_tokens,
        );
        unimplemented!("attn_scores_paged runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn attn_output_paged(
        scores: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        table: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
        block_tokens: usize,
    ) -> FloatTensor<Self> {
        let _ = (
            scores,
            vcache,
            out,
            table,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
            block_tokens,
        );
        unimplemented!("attn_output_paged runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn attn_cubek(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        let _ = (
            q, kcache, vcache, out, n_heads, n_kv, head_dim, seq_len, scale,
        );
        unimplemented!("attn_cubek runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn attn_cubek_prefill(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        n_queries: usize,
        seq_len: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        let _ = (
            q, kcache, vcache, out, n_heads, n_kv, head_dim, n_queries, seq_len, scale,
        );
        unimplemented!("attn_cubek_prefill runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn attn_gate(
        attn: FloatTensor<Self>,
        qfull: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (attn, qfull, out, n_heads, head_dim);
        unimplemented!("attn_gate runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn l2norm_heads(
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        eps: f32,
        scale: f32,
    ) -> FloatTensor<Self> {
        let _ = (x, out, n_heads, dim, eps, scale);
        unimplemented!("l2norm_heads runs on the cube backend")
    }

    #[fusion(meta = |qkv, ring, wconv, qout, kout, vout, pos, channels, key_dim| {
        let _ = (qkv, wconv, pos, channels, key_dim);
        (
            burn::backend::fusion::custom::TensorSpec::new(qout.shape.clone(), qout.dtype),
            burn::backend::fusion::custom::TensorSpec::new(kout.shape.clone(), kout.dtype),
            burn::backend::fusion::custom::TensorSpec::new(vout.shape.clone(), vout.dtype),
            burn::backend::fusion::custom::TensorSpec::new(ring.shape.clone(), ring.dtype),
        )
    })]
    fn conv1d_silu(
        qkv: FloatTensor<Self>,
        ring: FloatTensor<Self>,
        wconv: FloatTensor<Self>,
        qout: FloatTensor<Self>,
        kout: FloatTensor<Self>,
        vout: FloatTensor<Self>,
        pos: usize,
        channels: usize,
        key_dim: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        let _ = (qkv, ring, wconv, qout, kout, vout, pos, channels, key_dim);
        unimplemented!("conv1d_silu runs on the cube backend")
    }

    #[fusion(meta = |beta_in, alpha_in, dt_bias, a, decay, beta, n_heads| {
        let _ = (beta_in, alpha_in, dt_bias, a, n_heads);
        (
            burn::backend::fusion::custom::TensorSpec::new(decay.shape.clone(), decay.dtype),
            burn::backend::fusion::custom::TensorSpec::new(beta.shape.clone(), beta.dtype),
        )
    })]
    fn gdn_gates(
        beta_in: FloatTensor<Self>,
        alpha_in: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (beta_in, alpha_in, dt_bias, a, decay, beta, n_heads);
        unimplemented!("gdn_gates runs on the cube backend")
    }

    #[fusion(meta = |q, k, v, state, out, decay, beta, n_v_heads, n_k_heads, head_dim| {
        let _ = (q, k, v, decay, beta, n_v_heads, n_k_heads, head_dim);
        (
            burn::backend::fusion::custom::TensorSpec::new(state.shape.clone(), state.dtype),
            burn::backend::fusion::custom::TensorSpec::new(out.shape.clone(), out.dtype),
        )
    })]
    fn gdn_step(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        state: FloatTensor<Self>,
        out: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        n_v_heads: usize,
        n_k_heads: usize,
        head_dim: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (
            q, k, v, state, out, decay, beta, n_v_heads, n_k_heads, head_dim,
        );
        unimplemented!("gdn_step runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn gdn_norm(
        y: FloatTensor<Self>,
        inv: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        z: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        eps: f32,
        gate_sigmoid: u32,
    ) -> FloatTensor<Self> {
        let _ = (y, inv, weight, z, out, n_heads, dim, eps, gate_sigmoid);
        unimplemented!("gdn_norm runs on the cube backend")
    }

    #[fusion(meta = |qkv, z, beta_in, alpha_in, ring, wconv, dt_bias, a, state, norm_w, out, start, count, channels, key_dim, n_v_heads, eps, qscale, gate_sigmoid| {
        let _ = (qkv, z, beta_in, alpha_in, wconv, dt_bias, a, norm_w, start, count, channels, key_dim, n_v_heads, eps, qscale, gate_sigmoid);
        (
            burn::backend::fusion::custom::TensorSpec::new(state.shape.clone(), state.dtype),
            burn::backend::fusion::custom::TensorSpec::new(out.shape.clone(), out.dtype),
            burn::backend::fusion::custom::TensorSpec::new(ring.shape.clone(), ring.dtype),
        )
    })]
    fn gdn_chunk(
        qkv: FloatTensor<Self>,
        z: FloatTensor<Self>,
        beta_in: FloatTensor<Self>,
        alpha_in: FloatTensor<Self>,
        ring: FloatTensor<Self>,
        wconv: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        state: FloatTensor<Self>,
        norm_w: FloatTensor<Self>,
        out: FloatTensor<Self>,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        let _ = (
            qkv,
            z,
            beta_in,
            alpha_in,
            ring,
            wconv,
            dt_bias,
            a,
            state,
            norm_w,
            out,
            start,
            count,
            channels,
            key_dim,
            n_v_heads,
            eps,
            qscale,
            gate_sigmoid,
        );
        unimplemented!("gdn_chunk runs on the cube backend")
    }

    #[fusion(dtype = dst, shape = dst)]
    fn gdn_regroup(
        src: FloatTensor<Self>,
        dst: FloatTensor<Self>,
        rows: usize,
        hd: usize,
        nk: usize,
        rep: usize,
    ) -> FloatTensor<Self> {
        let _ = (src, dst, rows, hd, nk, rep);
        unimplemented!("gdn_regroup runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn embed_q6k(
        ids: FloatTensor<Self>,
        ids_len: usize,
        idx: usize,
        w: FloatTensor<Self>,
        w_words: usize,
        out: FloatTensor<Self>,
        dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (ids, ids_len, idx, w, w_words, out, dim);
        unimplemented!("embed_q6k runs on the cube backend")
    }

    #[fusion(dtype = out, shape = out)]
    fn embed_q2(
        kind: u32,
        ids: FloatTensor<Self>,
        ids_len: usize,
        idx: usize,
        w: FloatTensor<Self>,
        w_words: usize,
        out: FloatTensor<Self>,
        dim: usize,
    ) -> FloatTensor<Self> {
        let _ = (kind, ids, ids_len, idx, w, w_words, out, dim);
        unimplemented!("embed_q2 runs on the cube backend")
    }
}

impl Backend for CubeBackend {
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self> {
        tracing::trace_span!("swiglu_kernel").in_scope(|| {
            // A narrower dtype would read past the f32 words this kernel indexes.
            assert_eq!(gate.dtype, DType::F32, "swiglu kernel reads f32 words");
            assert_eq!(up.dtype, DType::F32, "swiglu kernel reads f32 words");
            gate.assert_is_on_same_device(&up);

            let gate = into_contiguous(gate);
            let up = into_contiguous(up);
            let shape = gate.shape();
            let n = shape.num_elements();
            assert_eq!(
                n,
                up.shape().num_elements(),
                "swiglu inputs must have the same number of elements"
            );

            let handle = gate.client.empty(n * gate.dtype.size());
            let out = CubeTensor::new_contiguous(
                gate.client.clone(),
                gate.device.clone(),
                shape,
                handle,
                gate.dtype,
            );
            // Slice kernel: the launch takes handles, not Burn's `TensorArg`.
            Ops::swiglu(&gate.client, &gate.handle, &up.handle, &out.handle, n);
            out
        })
    }

    fn swiglu_into(
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::swiglu(&out.client, &gate.handle, &up.handle, &out.handle, n);
        out
    }

    fn gelu_mul_into(
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::gelu_mul(&out.client, &gate.handle, &up.handle, &out.handle, n);
        out
    }

    fn rope_norm(
        x: FloatTensor<Self>,
        freq: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> FloatTensor<Self> {
        Ops::rope_norm(
            &x.client,
            &x.handle,
            &freq.handle,
            n_heads,
            head_dim,
            rope_dim,
            pos,
            theta,
        );
        x
    }

    fn rope_half(
        x: FloatTensor<Self>,
        freq: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) -> FloatTensor<Self> {
        Ops::rope_half(
            &x.client,
            &x.handle,
            &freq.handle,
            n_heads,
            head_dim,
            rope_dim,
            pos,
            theta,
        );
        x
    }

    fn scale_into(
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        factor: f32,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::scale_into(&out.client, &x.handle, &out.handle, factor, n);
        out
    }

    fn mul_slice(
        x: FloatTensor<Self>,
        table: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
        offset: usize,
    ) -> FloatTensor<Self> {
        Ops::mul_slice(
            &out.client,
            &x.handle,
            &table.handle,
            &out.handle,
            n,
            offset,
        );
        out
    }

    fn zero(out: FloatTensor<Self>, n: usize) -> FloatTensor<Self> {
        Ops::zero(&out.client, &out.handle, n);
        out
    }

    fn add_inplace(
        out: FloatTensor<Self>,
        delta: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::add_inplace(&out.client, &out.handle, &delta.handle, n);
        out
    }

    fn routed_topk(
        logits: FloatTensor<Self>,
        sel: FloatTensor<Self>,
        wt: FloatTensor<Self>,
        n: usize,
        k: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        Ops::routed_topk(&sel.client, &logits.handle, &sel.handle, &wt.handle, n, k);
        (sel, wt)
    }

    fn axpy(
        acc: FloatTensor<Self>,
        src: FloatTensor<Self>,
        weight: f32,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::axpy(&acc.client, &acc.handle, &src.handle, weight, n);
        acc
    }

    fn axpy_rows(
        acc: FloatTensor<Self>,
        src: FloatTensor<Self>,
        weights: FloatTensor<Self>,
        n_exp: usize,
        rows: usize,
    ) -> FloatTensor<Self> {
        Ops::axpy_rows(
            &acc.client,
            &acc.handle,
            &src.handle,
            &weights.handle,
            n_exp,
            rows,
        );
        acc
    }

    fn gated_add(
        routed: FloatTensor<Self>,
        shared: FloatTensor<Self>,
        glyph: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::gated_add(
            &routed.client,
            &routed.handle,
            &shared.handle,
            &glyph.handle,
            n,
        );
        routed
    }

    fn copy_f32(
        src: FloatTensor<Self>,
        src_off: usize,
        dst: FloatTensor<Self>,
        dst_off: usize,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::copy_f32(&dst.client, &src.handle, src_off, &dst.handle, dst_off, n);
        dst
    }

    fn rms_norm_heads(
        x: FloatTensor<Self>,
        w: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        eps: f32,
    ) -> FloatTensor<Self> {
        Ops::rms_norm_heads(
            &out.client,
            &x.handle,
            &w.handle,
            &out.handle,
            n_heads,
            dim,
            in_stride,
            eps,
        );
        out
    }

    fn hc_rms_norm(
        x: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        out: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        eps: f32,
    ) -> FloatTensor<Self> {
        Ops::hc_rms_norm(
            &out.client,
            &x.handle,
            &norm.handle,
            &out.handle,
            hc,
            ne,
            eps,
        );
        out
    }

    fn hc_rms_norm_q8(
        x: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        out: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        eps: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        Ops::hc_rms_norm_q8(
            &out.client,
            &x.handle,
            &norm.handle,
            &out.handle,
            &y.handle,
            &ys.handle,
            hc,
            ne,
            eps,
        );
        (out, y, ys)
    }

    fn hc_lo_act(buf: FloatTensor<Self>, scale: f32, n: usize) -> FloatTensor<Self> {
        Ops::hc_lo_act(&buf.client, &buf.handle, scale, n);
        buf
    }

    fn hc_gate_sum(
        xn: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        out: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        Ops::hc_gate_sum(
            &out.client,
            &xn.handle,
            &gate.handle,
            &out.handle,
            hc,
            ne,
            scale,
        );
        out
    }

    fn hc_combine(
        res: FloatTensor<Self>,
        sub: FloatTensor<Self>,
        inject: FloatTensor<Self>,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) -> FloatTensor<Self> {
        Ops::hc_combine(
            &res.client,
            &res.handle,
            &sub.handle,
            &inject.handle,
            hc,
            ne,
            inv_hc,
        );
        res
    }

    fn hadamard(
        x: FloatTensor<Self>,
        signs: FloatTensor<Self>,
        rows: usize,
        width: usize,
        block: usize,
        signs_after: u32,
    ) -> FloatTensor<Self> {
        Ops::hadamard(
            &x.client,
            &x.handle,
            &signs.handle,
            rows,
            width,
            block,
            signs_after != 0,
        );
        x
    }

    fn rope_apply(
        x: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) -> FloatTensor<Self> {
        Ops::rope_apply(
            &x.client, &x.handle, n_heads, head_dim, rope_dim, pos, freq_base,
        );
        x
    }

    fn rope_tail_apply(
        x: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) -> FloatTensor<Self> {
        Ops::rope_tail_apply(
            &x.client, &x.handle, n_heads, head_dim, rope_dim, pos, freq_base,
        );
        x
    }

    fn set_id(ids: FloatTensor<Self>, ids_len: usize, pos: usize, val: u32) -> FloatTensor<Self> {
        Ops::set_id(&ids.client, &ids.handle, ids_len, pos, val);
        ids
    }

    fn head_gather_scale(
        lo: FloatTensor<Self>,
        hi: FloatTensor<Self>,
        perm: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        out: FloatTensor<Self>,
        lo_rows: usize,
        n_vocab: usize,
    ) -> FloatTensor<Self> {
        Ops::head_gather_scale(
            &out.client,
            &lo.handle,
            &hi.handle,
            &perm.handle,
            &scale.handle,
            &out.handle,
            lo_rows,
            n_vocab,
        );
        out
    }

    fn argmax(
        logits: FloatTensor<Self>,
        vals: FloatTensor<Self>,
        idxs: FloatTensor<Self>,
        tok: FloatTensor<Self>,
        n: usize,
        chunks: usize,
    ) -> FloatTensor<Self> {
        Ops::argmax(
            &tok.client,
            &logits.handle,
            &vals.handle,
            &idxs.handle,
            &tok.handle,
            n,
            chunks,
        );
        tok
    }

    fn quantize_q8(
        x: FloatTensor<Self>,
        q: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        n: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        Ops::quantize_q8(&x.client, &x.handle, &q.handle, &scale.handle, n);
        (q, scale)
    }

    fn dequant_q8(
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n: usize,
    ) -> FloatTensor<Self> {
        Ops::dequant_q8(&out.client, &y.handle, &ys.handle, &out.handle, n);
        out
    }

    fn matvec(
        kind: u32,
        w: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        Ops::matvec(
            &out.client,
            format(kind),
            &w.handle,
            &y.handle,
            &ys.handle,
            &out.handle,
            out_dim,
            in_dim,
        );
        out
    }

    fn matvec_f32_act(
        kind: u32,
        w: FloatTensor<Self>,
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        Ops::matvec_f32_act(
            &out.client,
            format(kind),
            &w.handle,
            &x.handle,
            &out.handle,
            out_dim,
            in_dim,
        );
        out
    }

    fn matvec_scaled(
        kind: u32,
        w: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
    ) -> FloatTensor<Self> {
        Ops::matvec_scaled(
            &out.client,
            format(kind),
            &w.handle,
            &scale.handle,
            scale_len,
            scale_base1,
            &y.handle,
            &ys.handle,
            &out.handle,
            out_dim,
            in_dim,
        );
        out
    }

    fn matvec_iq_slots(
        kind: u32,
        w: FloatTensor<Self>,
        slots: FloatTensor<Self>,
        slot_bytes: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        act_stride: usize,
    ) -> FloatTensor<Self> {
        Ops::matvec_iq_slots(
            &out.client,
            format(kind),
            &w.handle,
            &slots.handle,
            n_experts,
            slot_bytes,
            &y.handle,
            &ys.handle,
            &out.handle,
            out_dim,
            in_dim,
            act_stride,
        );
        out
    }

    fn matmul(
        kind: u32,
        w: FloatTensor<Self>,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        Ops::matmul(
            &out.client,
            format(kind),
            &w.handle,
            &y.handle,
            &ys.handle,
            &out.handle,
            out_dim,
            in_dim,
            m,
        );
        out
    }

    fn matmul_scaled(
        kind: u32,
        w: FloatTensor<Self>,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        Ops::matmul_scaled(
            &out.client,
            format(kind),
            &w.handle,
            &scale.handle,
            scale_len,
            scale_base1,
            &y.handle,
            &ys.handle,
            &out.handle,
            out_dim,
            in_dim,
            m,
        );
        out
    }

    fn matmul_eq_grouped(
        kind: u32,
        w: FloatTensor<Self>,
        w_words: usize,
        scale: FloatTensor<Self>,
        scale_len: usize,
        scale_base1: usize,
        y: FloatTensor<Self>,
        ys: FloatTensor<Self>,
        pairs: FloatTensor<Self>,
        pairs_len: usize,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        pair_start: usize,
        n_tokens: usize,
        m_pairs: usize,
        w_base: usize,
        by_pair: u32,
        n_used: usize,
    ) -> FloatTensor<Self> {
        Ops::matmul_eq_grouped(
            &out.client,
            format(kind),
            &w.handle,
            w_words,
            &scale.handle,
            scale_len,
            scale_base1,
            &y.handle,
            &ys.handle,
            &pairs.handle,
            pairs_len,
            &out.handle,
            out_dim,
            in_dim,
            pair_start,
            n_tokens,
            m_pairs,
            w_base,
            by_pair,
            n_used,
        );
        out
    }

    fn kq_fma(
        kind: u32,
        w: FloatTensor<Self>,
        a: FloatTensor<Self>,
        out: FloatTensor<Self>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> FloatTensor<Self> {
        Ops::kq_fma(
            &out.client,
            format(kind),
            &w.handle,
            &a.handle,
            &out.handle,
            out_dim,
            in_dim,
            m,
        );
        out
    }

    fn kv_store(
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        pos: usize,
        n_kv: usize,
        head_dim: usize,
        ctx: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        Ops::kv_store(
            &kcache.client,
            &k.handle,
            &v.handle,
            &kcache.handle,
            &vcache.handle,
            pos,
            n_kv,
            head_dim,
            ctx,
        );
        (kcache, vcache)
    }

    fn attn_scores(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_scores(
            &scores.client,
            &q.handle,
            &kcache.handle,
            &scores.handle,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
        );
        scores
    }

    fn attn_softmax(
        scores: FloatTensor<Self>,
        n_heads: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_softmax(&scores.client, &scores.handle, n_heads, seq_len, ctx, t0);
        scores
    }

    fn attn_output(
        scores: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_output(
            &out.client,
            &scores.handle,
            &vcache.handle,
            &out.handle,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
        );
        out
    }

    fn attn_scores_paged(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        scores: FloatTensor<Self>,
        table: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
        block_tokens: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_scores_paged(
            &scores.client,
            &q.handle,
            &kcache.handle,
            &scores.handle,
            &table.handle,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
            block_tokens,
        );
        scores
    }

    fn attn_output_paged(
        scores: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        table: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
        block_tokens: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_output_paged(
            &out.client,
            &scores.handle,
            &vcache.handle,
            &out.handle,
            &table.handle,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
            block_tokens,
        );
        out
    }

    fn attn_cubek(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        let mut scratch = crate::attention::DecodeScratch::new();
        Ops::attn_cubek(
            &out.client,
            &q.handle,
            &kcache.handle,
            &vcache.handle,
            &out.handle,
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            scale,
            &mut scratch,
        )
        .expect("cubek decode attention");
        out
    }

    fn attn_cubek_prefill(
        q: FloatTensor<Self>,
        kcache: FloatTensor<Self>,
        vcache: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        n_queries: usize,
        seq_len: usize,
        scale: f32,
    ) -> FloatTensor<Self> {
        let mut scratch = crate::attention::DecodeScratch::new();
        Ops::attn_cubek_prefill(
            &out.client,
            &q.handle,
            &kcache.handle,
            &vcache.handle,
            &out.handle,
            n_heads,
            n_kv,
            head_dim,
            n_queries,
            seq_len,
            scale,
            &mut scratch,
        )
        .expect("cubek prefill attention");
        out
    }

    fn attn_gate(
        attn: FloatTensor<Self>,
        qfull: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        head_dim: usize,
    ) -> FloatTensor<Self> {
        Ops::attn_gate(
            &out.client,
            &attn.handle,
            &qfull.handle,
            &out.handle,
            n_heads,
            head_dim,
        );
        out
    }

    fn l2norm_heads(
        x: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        eps: f32,
        scale: f32,
    ) -> FloatTensor<Self> {
        Ops::l2norm_heads(
            &out.client,
            &x.handle,
            &out.handle,
            n_heads,
            dim,
            eps,
            scale,
        );
        out
    }

    fn conv1d_silu(
        qkv: FloatTensor<Self>,
        ring: FloatTensor<Self>,
        wconv: FloatTensor<Self>,
        qout: FloatTensor<Self>,
        kout: FloatTensor<Self>,
        vout: FloatTensor<Self>,
        pos: usize,
        channels: usize,
        key_dim: usize,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    ) {
        Ops::conv1d_silu(
            &qout.client,
            &qkv.handle,
            &ring.handle,
            &wconv.handle,
            &qout.handle,
            &kout.handle,
            &vout.handle,
            pos,
            channels,
            key_dim,
        );
        (qout, kout, vout, ring)
    }

    fn gdn_gates(
        beta_in: FloatTensor<Self>,
        alpha_in: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        n_heads: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        Ops::gdn_gates(
            &decay.client,
            &beta_in.handle,
            &alpha_in.handle,
            &dt_bias.handle,
            &a.handle,
            &decay.handle,
            &beta.handle,
            n_heads,
        );
        (decay, beta)
    }

    fn gdn_step(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        state: FloatTensor<Self>,
        out: FloatTensor<Self>,
        decay: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        n_v_heads: usize,
        n_k_heads: usize,
        head_dim: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        Ops::gdn_step(
            &out.client,
            &q.handle,
            &k.handle,
            &v.handle,
            &state.handle,
            &out.handle,
            &decay.handle,
            &beta.handle,
            n_v_heads,
            n_k_heads,
            head_dim,
        );
        (state, out)
    }

    fn gdn_norm(
        y: FloatTensor<Self>,
        inv: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        z: FloatTensor<Self>,
        out: FloatTensor<Self>,
        n_heads: usize,
        dim: usize,
        eps: f32,
        gate_sigmoid: u32,
    ) -> FloatTensor<Self> {
        Ops::gdn_norm(
            &out.client,
            &y.handle,
            &inv.handle,
            &weight.handle,
            &z.handle,
            &out.handle,
            n_heads,
            dim,
            eps,
            gate_sigmoid,
        );
        out
    }

    fn gdn_chunk(
        qkv: FloatTensor<Self>,
        z: FloatTensor<Self>,
        beta_in: FloatTensor<Self>,
        alpha_in: FloatTensor<Self>,
        ring: FloatTensor<Self>,
        wconv: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        a: FloatTensor<Self>,
        state: FloatTensor<Self>,
        norm_w: FloatTensor<Self>,
        out: FloatTensor<Self>,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
        Ops::gdn_chunk(
            &out.client,
            &qkv.handle,
            &z.handle,
            &beta_in.handle,
            &alpha_in.handle,
            &ring.handle,
            &wconv.handle,
            &dt_bias.handle,
            &a.handle,
            &state.handle,
            &norm_w.handle,
            &out.handle,
            start,
            count,
            channels,
            key_dim,
            n_v_heads,
            eps,
            qscale,
            gate_sigmoid,
        );
        (state, out, ring)
    }

    fn gdn_regroup(
        src: FloatTensor<Self>,
        dst: FloatTensor<Self>,
        rows: usize,
        hd: usize,
        nk: usize,
        rep: usize,
    ) -> FloatTensor<Self> {
        Ops::gdn_regroup(&dst.client, &src.handle, &dst.handle, rows, hd, nk, rep);
        dst
    }

    fn embed_q6k(
        ids: FloatTensor<Self>,
        ids_len: usize,
        idx: usize,
        w: FloatTensor<Self>,
        w_words: usize,
        out: FloatTensor<Self>,
        dim: usize,
    ) -> FloatTensor<Self> {
        Ops::embed_q6k(
            &out.client,
            &ids.handle,
            ids_len,
            idx,
            &w.handle,
            w_words,
            &out.handle,
            dim,
        );
        out
    }

    fn embed_q2(
        kind: u32,
        ids: FloatTensor<Self>,
        ids_len: usize,
        idx: usize,
        w: FloatTensor<Self>,
        w_words: usize,
        out: FloatTensor<Self>,
        dim: usize,
    ) -> FloatTensor<Self> {
        Ops::embed_q2(
            &out.client,
            format(kind),
            &ids.handle,
            ids_len,
            idx,
            &w.handle,
            w_words,
            &out.handle,
            dim,
        );
        out
    }
}

impl Backend for Flex {}

/// Host entry. [`Dispatch`] picks the device the tensors are on.
pub fn swiglu(gate: Tensor<1>, up: Tensor<1>) -> Tensor<1> {
    tracing::trace_span!("swiglu").in_scope(|| {
        let out = Dispatch::swiglu(gate.into_dispatch(), up.into_dispatch());
        Tensor::from_dispatch(out)
    })
}

/// First `n` elements, written into the caller's buffer.
pub fn swiglu_into(gate: Tensor<1>, up: Tensor<1>, out: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::swiglu_into(
        gate.into_dispatch(),
        up.into_dispatch(),
        out.into_dispatch(),
        n,
    ))
}

/// `out = gelu(gate) * up`, the Gemma feed-forward activation.
pub fn gelu_mul_into(gate: Tensor<1>, up: Tensor<1>, out: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::gelu_mul_into(
        gate.into_dispatch(),
        up.into_dispatch(),
        out.into_dispatch(),
        n,
    ))
}

/// Interleaved RoPE weighted by the model's per-pair frequency factors.
pub fn rope_norm(
    x: Tensor<1>,
    freq: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) -> Tensor<1> {
    float(Dispatch::rope_norm(
        x.into_dispatch(),
        freq.into_dispatch(),
        n_heads,
        head_dim,
        rope_dim,
        pos,
        theta,
    ))
}

pub fn rope_half(
    x: Tensor<1>,
    freq: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) -> Tensor<1> {
    float(Dispatch::rope_half(
        x.into_dispatch(),
        freq.into_dispatch(),
        n_heads,
        head_dim,
        rope_dim,
        pos,
        theta,
    ))
}

/// `out = x * factor` over the first `n` elements.
pub fn scale_into(x: Tensor<1>, out: Tensor<1>, factor: f32, n: usize) -> Tensor<1> {
    float(Dispatch::scale_into(
        x.into_dispatch(),
        out.into_dispatch(),
        factor,
        n,
    ))
}

/// `out = x * table[offset .. offset + n]`.
pub fn mul_slice(
    x: Tensor<1>,
    table: Tensor<1>,
    out: Tensor<1>,
    n: usize,
    offset: usize,
) -> Tensor<1> {
    float(Dispatch::mul_slice(
        x.into_dispatch(),
        table.into_dispatch(),
        out.into_dispatch(),
        n,
        offset,
    ))
}

fn float(out: FloatTensor<Dispatch>) -> Tensor<1> {
    Tensor::from_dispatch(out)
}

/// Vulkan device the forward path places activations on.
///
/// The `rocm` feature additionally compiles the HIP runtime in, and
/// `HOSHINO_DEVICE=rocm` then picks it instead; every other value keeps Vulkan.
pub fn vulkan_device() -> burn::tensor::Device {
    #[cfg(feature = "rocm")]
    if std::env::var("HOSHINO_DEVICE")
        .map(|v| v.eq_ignore_ascii_case("rocm"))
        .unwrap_or(false)
    {
        return burn::tensor::Device::rocm(0);
    }
    burn::tensor::Device::vulkan(burn::tensor::DeviceKind::DefaultDevice)
}

/// Blocks until queued Vulkan work finishes. Callers aborting a generation use
/// this so cancelled compute does not keep occupying the GPU.
pub fn sync() {
    if let Err(e) = vulkan_device().sync() {
        tracing::warn!(error = %e, "device sync failed after cancellation");
    }
}

/// `n` uninitialized f32 elements. Callers that read them zero first.
pub fn alloc_f32(device: &burn::tensor::Device, n: usize) -> Tensor<1> {
    Tensor::<1>::empty(
        [n],
        burn::tensor::TensorCreationOptions::new(device.clone()).with_dtype(DType::F32),
    )
}

/// Host floats, bit-preserving. Packed weights go through [`upload_bytes`].
pub fn upload_f32(device: &burn::tensor::Device, values: &[f32]) -> Tensor<1> {
    Tensor::<1>::from_data(
        burn::tensor::TensorData::new(values.to_vec(), [values.len()]),
        device,
    )
}

/// Host u32 table uploaded as f32 bits; kernels read it back as `&[u32]`
/// (the same bit layout [`write_u32`] uses).
pub fn upload_u32(device: &burn::tensor::Device, values: &[u32]) -> Tensor<1> {
    let bits: Vec<f32> = values.iter().copied().map(f32::from_bits).collect();
    upload_f32(device, &bits)
}

/// Raw bytes as an f32-aligned buffer. The extra pad is the spare word the
/// block loaders already read past the tensor.
pub fn upload_bytes(device: &burn::tensor::Device, bytes: &[u8]) -> Tensor<1> {
    let mut padded = bytes.to_vec();
    padded.extend(std::iter::repeat_n(0, (4 - padded.len() % 4) % 4));
    let n = padded.len() / 4;
    Tensor::<1>::from_data(
        burn::tensor::TensorData::from_bytes_vec(padded, [n], DType::F32),
        device,
    )
}

/// Writes bytes into an existing f32 buffer at a byte offset.
///
/// The handle must already be allocated; only the copy is issued, so a slot
/// that left the arena is refilled without a new buffer or pipeline.
pub fn write_bytes_at(arena: &Tensor<1>, offset: usize, bytes: &[u8]) {
    write_owned_at(arena, offset, bytes.to_vec());
}

/// Owned form of [`write_bytes_at`]: `from_bytes_vec` takes the allocation
/// instead of copying it a second time.
pub fn write_owned_at(arena: &Tensor<1>, offset: usize, bytes: Vec<u8>) {
    let cube: CubeTensor = arena
        .clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .expect("arena is a cube tensor");
    let total = arena.dims()[0] * 4;
    let handle = cube
        .handle
        .clone()
        .offset_start(offset as u64)
        .offset_end(total.saturating_sub(offset + bytes.len()) as u64);
    cube.client
        .write(&handle, burn::cubecl::bytes::Bytes::from_bytes_vec(bytes));
}

/// Batched form of [`write_bytes_at`]: one cube-tensor conversion for the
/// whole batch, then one queued write per region. The copies still ride the
/// client queue in order; what disappears is the per-slice buffer clone and
/// primitive conversion that preceded every expert-slice upload.
pub fn write_bytes_at_many(arena: &Tensor<1>, items: &[(usize, &[u8])]) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        write_bytes_at(arena, items[0].0, items[0].1);
        return;
    }
    let cube: CubeTensor = arena
        .clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .expect("arena is a cube tensor");
    let total = arena.dims()[0] * 4;
    for (offset, bytes) in items {
        let handle = cube
            .handle
            .clone()
            .offset_start(*offset as u64)
            .offset_end(total.saturating_sub(offset + bytes.len()) as u64);
        cube.client.write(
            &handle,
            burn::cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
        );
    }
}

/// Owned form of [`write_bytes_at_many`]: the caller hands over each slice's
/// allocation, so `from_bytes_vec` takes it without a second copy. Padding to
/// a word multiple is the caller's job (the arena flush does it while it
/// already owns the Vec).
pub fn write_owned_at_many(arena: &Tensor<1>, items: Vec<(usize, Vec<u8>)>) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        let (offset, bytes) = &items[0];
        write_bytes_at(arena, *offset, bytes);
        return;
    }
    let cube: CubeTensor = arena
        .clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .expect("arena is a cube tensor");
    let total = arena.dims()[0] * 4;
    for (offset, bytes) in items {
        let handle = cube
            .handle
            .clone()
            .offset_start(offset as u64)
            .offset_end(total.saturating_sub(offset + bytes.len()) as u64);
        cube.client
            .write(&handle, burn::cubecl::bytes::Bytes::from_bytes_vec(bytes));
    }
}

/// A view of `words` f32 words of an existing buffer at a word offset.
///
/// Slot view without the per-call cube-tensor conversion. `arena` is the
/// already-converted primitive; callers that mint many views of one arena
/// (one per expert launch) convert once and reuse, the same reason
/// `write_bytes_at_many` exists.
pub type ArenaCube = CubeTensor;

/// Convert an arena tensor to its cube primitive once, for many views.
pub fn arena_cube(arena: &Tensor<1>) -> CubeTensor {
    arena
        .clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .expect("arena is a cube tensor")
}

pub fn view_words_at_cube(
    arena: &CubeTensor,
    word_offset: usize,
    words: usize,
    total_bytes: u64,
) -> Tensor<1> {
    let start = (word_offset * 4) as u64;
    let mut cube = arena.clone();
    cube.handle = cube
        .handle
        .clone()
        .offset_start(start)
        .offset_end(total_bytes.saturating_sub((word_offset * 4 + words * 4) as u64));
    Tensor::<1>::from_primitive::<burn_cubecl::Cube>(cube)
}

/// Two halves of one `2k` buffer as independent views, for kernels that
/// take separate sel/wt pointers but should sync once. Offsets are word
/// counts; `words` per half.
pub fn arena_views_2k(buf: &Tensor<1>, k: usize) -> (Tensor<1>, Tensor<1>) {
    (view_words_at(buf, 0, k), view_words_at(buf, k, k))
}

pub fn view_words_at(arena: &Tensor<1>, word_offset: usize, words: usize) -> Tensor<1> {
    let mut cube: CubeTensor = arena
        .clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .expect("arena is a cube tensor");
    let start = (word_offset * 4) as u64;
    let total = arena.dims()[0] * 4;
    cube.handle = cube
        .handle
        .clone()
        .offset_start(start)
        .offset_end(total.saturating_sub(word_offset * 4 + words * 4) as u64);
    Tensor::<1>::from_primitive::<burn_cubecl::Cube>(cube)
}

pub fn read_f32(buf: &Tensor<1>, n: usize) -> Result<Vec<f32>, String> {
    let data = tracing::debug_span!("read_f32.into_data").in_scope(|| buf.clone().into_data());
    let all = tracing::debug_span!("read_f32.as_slice")
        .in_scope(|| data.as_slice::<f32>().map(|s| s.to_vec()))
        .map_err(|e| e.to_string())?;
    if all.len() < n {
        return Err(format!(
            "device buffer has {} elements, need {n}",
            all.len()
        ));
    }
    Ok(all[..n].to_vec())
}

/// Read `n` floats starting at `offset` by copying that range into a scratch
/// buffer first. A plain readback copies the whole tensor, which for a
/// window-sized KV pool is hundreds of megabytes per layer, i.e. seconds per
/// request; a tensor view is not usable here because `into_data` on one panics.
pub fn read_f32_at(buf: &Tensor<1>, offset: usize, n: usize) -> Result<Vec<f32>, String> {
    if offset == 0 && n >= buf.dims()[0] {
        return read_f32(buf, n);
    }
    let scratch = alloc_f32(&buf.device(), n);
    let scratch = copy_f32(buf.clone(), offset, scratch, 0, n);
    read_f32(&scratch, n)
}

/// `ids` and the sampled token are u32 bit patterns in an f32 allocation,
/// the same layout the kernels index.
pub fn read_u32(buf: &Tensor<1>, n: usize) -> Result<Vec<u32>, String> {
    Ok(read_f32(buf, n)?.into_iter().map(f32::to_bits).collect())
}

pub fn write_f32(buf: Tensor<1>, vals: &[f32]) -> Tensor<1> {
    write_f32_at(buf, 0, vals)
}

pub fn write_f32_at(buf: Tensor<1>, off: usize, vals: &[f32]) -> Tensor<1> {
    if vals.is_empty() {
        return buf;
    }
    let src = upload_f32(&buf.device(), vals);
    copy_f32(src, 0, buf, off, vals.len())
}

pub fn write_u32(buf: Tensor<1>, vals: &[u32]) -> Tensor<1> {
    let bits: Vec<f32> = vals.iter().copied().map(f32::from_bits).collect();
    write_f32(buf, &bits)
}

pub fn zero(out: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::zero(out.into_dispatch(), n))
}

pub fn add_inplace(out: Tensor<1>, delta: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::add_inplace(
        out.into_dispatch(),
        delta.into_dispatch(),
        n,
    ))
}

/// On-device top-k over `n` router logits: returns `k` (expert id, weight)
/// pairs ranked heaviest first, weights renormalized over the selected set.
/// Equivalent to reading the logits back and calling `route()`, except the
/// sort runs on the device and the readback is `2k` numbers.
pub fn routed_topk(
    logits: Tensor<1>,
    sel: Tensor<1>,
    wt: Tensor<1>,
    n: usize,
    k: usize,
) -> (Tensor<1>, Tensor<1>) {
    let (a, b) = Dispatch::routed_topk(
        logits.into_dispatch(),
        sel.into_dispatch(),
        wt.into_dispatch(),
        n,
        k,
    );
    (float(a), float(b))
}

pub fn axpy(acc: Tensor<1>, src: Tensor<1>, weight: f32, n: usize) -> Tensor<1> {
    float(Dispatch::axpy(
        acc.into_dispatch(),
        src.into_dispatch(),
        weight,
        n,
    ))
}

/// Weighted sum of `n_exp` expert output rows: `acc[i] += sum_e w[e] * src[e * rows + i]`.
pub fn axpy_rows(
    acc: Tensor<1>,
    src: Tensor<1>,
    weights: Tensor<1>,
    n_exp: usize,
    rows: usize,
) -> Tensor<1> {
    float(Dispatch::axpy_rows(
        acc.into_dispatch(),
        src.into_dispatch(),
        weights.into_dispatch(),
        n_exp,
        rows,
    ))
}

/// routed + sigmoid(glyph[0]) * shared, with the gate applied on the device.
pub fn gated_add(routed: Tensor<1>, shared: Tensor<1>, glyph: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::gated_add(
        routed.into_dispatch(),
        shared.into_dispatch(),
        glyph.into_dispatch(),
        n,
    ))
}

pub fn copy_f32(
    src: Tensor<1>,
    src_off: usize,
    dst: Tensor<1>,
    dst_off: usize,
    n: usize,
) -> Tensor<1> {
    float(Dispatch::copy_f32(
        src.into_dispatch(),
        src_off,
        dst.into_dispatch(),
        dst_off,
        n,
    ))
}

pub fn rms_norm_heads(
    x: Tensor<1>,
    w: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    eps: f32,
) -> Tensor<1> {
    float(Dispatch::rms_norm_heads(
        x.into_dispatch(),
        w.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        dim,
        in_stride,
        eps,
    ))
}

pub fn hc_rms_norm(
    x: Tensor<1>,
    norm: Tensor<1>,
    out: Tensor<1>,
    hc: usize,
    ne: usize,
    eps: f32,
) -> Tensor<1> {
    float(Dispatch::hc_rms_norm(
        x.into_dispatch(),
        norm.into_dispatch(),
        out.into_dispatch(),
        hc,
        ne,
        eps,
    ))
}

/// Per-stream RMS norm plus the Q8 quantize of its output in one launch.
pub fn hc_rms_norm_q8(
    x: Tensor<1>,
    norm: Tensor<1>,
    out: Tensor<1>,
    y: Tensor<1>,
    ys: Tensor<1>,
    hc: usize,
    ne: usize,
    eps: f32,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let (a, b, c) = Dispatch::hc_rms_norm_q8(
        x.into_dispatch(),
        norm.into_dispatch(),
        out.into_dispatch(),
        y.into_dispatch(),
        ys.into_dispatch(),
        hc,
        ne,
        eps,
    );
    (float(a), float(b), float(c))
}

pub fn hc_lo_act(buf: Tensor<1>, scale: f32, n: usize) -> Tensor<1> {
    float(Dispatch::hc_lo_act(buf.into_dispatch(), scale, n))
}

pub fn hc_gate_sum(
    xn: Tensor<1>,
    gate: Tensor<1>,
    out: Tensor<1>,
    hc: usize,
    ne: usize,
    scale: f32,
) -> Tensor<1> {
    float(Dispatch::hc_gate_sum(
        xn.into_dispatch(),
        gate.into_dispatch(),
        out.into_dispatch(),
        hc,
        ne,
        scale,
    ))
}

pub fn hc_combine(
    res: Tensor<1>,
    sub: Tensor<1>,
    inject: Tensor<1>,
    hc: usize,
    ne: usize,
    inv_hc: f32,
) -> Tensor<1> {
    float(Dispatch::hc_combine(
        res.into_dispatch(),
        sub.into_dispatch(),
        inject.into_dispatch(),
        hc,
        ne,
        inv_hc,
    ))
}

pub fn hadamard(
    x: Tensor<1>,
    signs: Tensor<1>,
    rows: usize,
    width: usize,
    block: usize,
    signs_after: bool,
) -> Tensor<1> {
    float(Dispatch::hadamard(
        x.into_dispatch(),
        signs.into_dispatch(),
        rows,
        width,
        block,
        u32::from(signs_after),
    ))
}

pub fn rope_apply(
    x: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) -> Tensor<1> {
    float(Dispatch::rope_apply(
        x.into_dispatch(),
        n_heads,
        head_dim,
        rope_dim,
        pos,
        freq_base,
    ))
}

/// Tail-layout RoPE on the device, see `rope_tail_apply` in ops.
pub fn rope_tail_apply(
    x: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) -> Tensor<1> {
    float(Dispatch::rope_tail_apply(
        x.into_dispatch(),
        n_heads,
        head_dim,
        rope_dim,
        pos,
        freq_base,
    ))
}

pub fn set_id(ids: Tensor<1>, ids_len: usize, pos: usize, val: u32) -> Tensor<1> {
    float(Dispatch::set_id(ids.into_dispatch(), ids_len, pos, val))
}

/// Gather the head's stored half-logit vectors into vocabulary order with
/// each row's companion scale: `out[v] = dot[perm[v]] * scale[perm[v]]`.
pub fn head_gather_scale(
    lo: Tensor<1>,
    hi: Tensor<1>,
    perm: Tensor<1>,
    scale: Tensor<1>,
    out: Tensor<1>,
    lo_rows: usize,
    n_vocab: usize,
) -> Tensor<1> {
    float(Dispatch::head_gather_scale(
        lo.into_dispatch(),
        hi.into_dispatch(),
        perm.into_dispatch(),
        scale.into_dispatch(),
        out.into_dispatch(),
        lo_rows,
        n_vocab,
    ))
}

pub fn argmax(
    logits: Tensor<1>,
    vals: Tensor<1>,
    idxs: Tensor<1>,
    tok: Tensor<1>,
    n: usize,
    chunks: usize,
) -> Tensor<1> {
    float(Dispatch::argmax(
        logits.into_dispatch(),
        vals.into_dispatch(),
        idxs.into_dispatch(),
        tok.into_dispatch(),
        n,
        chunks,
    ))
}

pub fn quantize_q8(
    x: Tensor<1>,
    q: Tensor<1>,
    scale: Tensor<1>,
    n: usize,
) -> (Tensor<1>, Tensor<1>) {
    let (q, scale) = Dispatch::quantize_q8(
        x.into_dispatch(),
        q.into_dispatch(),
        scale.into_dispatch(),
        n,
    );
    (float(q), float(scale))
}

pub fn dequant_q8(y: Tensor<1>, ys: Tensor<1>, out: Tensor<1>, n: usize) -> Tensor<1> {
    float(Dispatch::dequant_q8(
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        n,
    ))
}

pub fn matvec(
    kind: u32,
    w: Tensor<1>,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> Tensor<1> {
    float(Dispatch::matvec(
        kind,
        w.into_dispatch(),
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
    ))
}

/// K-quant matvec off unquantized f32 activations: `out[r] = dot(dequant(w row
/// r), x)`. Only `Q4_K`, `Q5_K` and `Q6_K` are implemented; the caller keeps
/// the `quantize_q8` path for every other format.
pub fn matvec_f32_act(
    kind: u32,
    w: Tensor<1>,
    x: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> Tensor<1> {
    float(Dispatch::matvec_f32_act(
        kind,
        w.into_dispatch(),
        x.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
    ))
}

/// Quantized matvec with companion row scales (Elastic formats).
#[allow(clippy::too_many_arguments)]
pub fn matvec_scaled(
    kind: u32,
    w: Tensor<1>,
    scale: Tensor<1>,
    scale_len: usize,
    scale_base1: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> Tensor<1> {
    float(Dispatch::matvec_scaled(
        kind,
        w.into_dispatch(),
        scale.into_dispatch(),
        scale_len,
        scale_base1,
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
    ))
}

/// Batched IQ matvec over several expert slots in one arena tensor: expert
/// `e`'s rows start at byte offset `slots[e] * slot_bytes`; activation is
/// shared (`act_stride == 0`) or at `e * in_dim` in a concatenated buffer.
pub fn matvec_iq_slots(
    kind: u32,
    w: Tensor<1>,
    slots: Tensor<1>,
    slot_bytes: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    act_stride: usize,
) -> Tensor<1> {
    float(Dispatch::matvec_iq_slots(
        kind,
        w.into_dispatch(),
        slots.into_dispatch(),
        slot_bytes,
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        n_experts,
        out_dim,
        in_dim,
        act_stride,
    ))
}

pub fn matmul(
    kind: u32,
    w: Tensor<1>,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    float(Dispatch::matmul(
        kind,
        w.into_dispatch(),
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
        m,
    ))
}

/// Batched quantized matmul with companion row scales (Elastic formats).
#[allow(clippy::too_many_arguments)]
pub fn matmul_scaled(
    kind: u32,
    w: Tensor<1>,
    scale: Tensor<1>,
    scale_len: usize,
    scale_base1: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    float(Dispatch::matmul_scaled(
        kind,
        w.into_dispatch(),
        scale.into_dispatch(),
        scale_len,
        scale_base1,
        y.into_dispatch(),
        ys.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
        m,
    ))
}

/// Big-tile Elastic prefill GEMM over f32 activations.
#[allow(clippy::too_many_arguments)]
pub fn matmul_eq_fma(
    kind: u32,
    w: Tensor<1>,
    scale: Tensor<1>,
    scale_len: usize,
    scale_base1: usize,
    x: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "matmul_eq_fma weight");
    let sc = cube_of(&scale, "matmul_eq_fma scale");
    let xc = cube_of(&x, "matmul_eq_fma input");
    let oc = cube_of(&out, "matmul_eq_fma output");
    Ops::matmul_eq_fma(
        &oc.client,
        kind,
        &wc.handle,
        &sc.handle,
        scale_len,
        scale_base1,
        &xc.handle,
        &oc.handle,
        out_dim,
        in_dim,
        m,
    );
    out
}

/// Whether the all-experts EQ1 prefill GEMM covers this shape.
pub fn eq1_group_fma_covers(out_dim: usize, in_dim: usize) -> bool {
    Ops::eq1_group_fma_covers(out_dim, in_dim)
}

/// All-experts EQ1 prefill GEMM over f32 activations.
#[allow(clippy::too_many_arguments)]
pub fn matmul_eq1_grouped_all(
    w: Tensor<1>,
    scale: Tensor<1>,
    x: Tensor<1>,
    pairs: Tensor<1>,
    starts: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    n_expert: usize,
    slice_bytes: usize,
    w_base0: usize,
    m_pairs: usize,
    by_pair: u32,
    n_used: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "eq1_grouped weight");
    let sc = cube_of(&scale, "eq1_grouped scale");
    let xc = cube_of(&x, "eq1_grouped input");
    let pc = cube_of(&pairs, "eq1_grouped pairs");
    let stc = cube_of(&starts, "eq1_grouped starts");
    let oc = cube_of(&out, "eq1_grouped output");
    let scale_len = scale.dims()[0];
    let w_words = w.dims()[0];
    let x_len = x.dims()[0];
    let pairs_len = pairs.dims()[0];
    let starts_len = starts.dims()[0];
    Ops::matmul_eq1_grouped_all(
        &oc.client,
        &wc.handle,
        w_words,
        &sc.handle,
        scale_len,
        &xc.handle,
        x_len,
        &pc.handle,
        pairs_len,
        &stc.handle,
        starts_len,
        &oc.handle,
        out_dim,
        in_dim,
        n_expert,
        slice_bytes,
        w_base0,
        m_pairs,
        by_pair,
        n_used,
    );
    out
}

fn cube_of(t: &Tensor<1>, what: &str) -> CubeTensor {
    t.clone()
        .try_into_primitive::<burn_cubecl::Cube>()
        .unwrap_or_else(|_| panic!("{what} is a cube tensor"))
}

/// Batched F32 matmul (router, shared-expert gate scalar): f32 weights, f32
/// activations, 4-token tile.
pub fn matmul_f32(
    w: Tensor<1>,
    x: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "matmul_f32 weight");
    let xc = cube_of(&x, "matmul_f32 input");
    let oc = cube_of(&out, "matmul_f32 output");
    Ops::matmul_f32(
        &oc.client, &wc.handle, &xc.handle, &oc.handle, out_dim, in_dim, m,
    );
    out
}

/// One routed expert's batched IQ matmul over its pair list (`pairs` are u32
/// bit patterns in an f32 allocation).
#[allow(clippy::too_many_arguments)]
pub fn matmul_iq_grouped(
    kind: u32,
    w: Tensor<1>,
    w_words: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    pairs: Tensor<1>,
    pairs_len: usize,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "grouped weight");
    let yc = cube_of(&y, "grouped input");
    let ysc = cube_of(&ys, "grouped scale");
    let pc = cube_of(&pairs, "grouped pairs");
    let oc = cube_of(&out, "grouped output");
    Ops::matmul_iq_grouped(
        &oc.client,
        format(kind),
        &wc.handle,
        w_words,
        &yc.handle,
        &ysc.handle,
        &pc.handle,
        pairs_len,
        &oc.handle,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        m_pairs,
        w_base,
        by_pair,
        n_used,
    );
    out
}

/// Tiled shared-memory prefill GEMM for K-quant and Q8_0 weights.
#[allow(clippy::too_many_arguments)]
pub fn matmul_mm_lds(
    kind: u32,
    w: Tensor<1>,
    w_words: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "mm lds weight");
    let yc = cube_of(&y, "mm lds input");
    let ysc = cube_of(&ys, "mm lds scale");
    let oc = cube_of(&out, "mm lds output");
    crate::matmul_lds_launch(
        &oc.client,
        &wc.handle,
        w_words,
        &yc.handle,
        in_dim * m,
        &ysc.handle,
        in_dim / 32 * m,
        &oc.handle,
        out_dim,
        in_dim,
        m,
        kind,
        0usize,
        0usize,
        0usize,
    );
    out
}

/// Register-blocked tile GEMM: one decode of a weight tile feeds a `P x P`
/// block of outputs per thread.
#[allow(clippy::too_many_arguments)]
pub fn tile_gemm(
    kind: u32,
    w: Tensor<1>,
    w_words: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "tile gemm weight");
    let yc = cube_of(&y, "tile gemm input");
    let ysc = cube_of(&ys, "tile gemm scale");
    let oc = cube_of(&out, "tile gemm output");
    crate::tile_gemm_launch(
        &oc.client,
        &wc.handle,
        w_words,
        &yc.handle,
        in_dim * m,
        &ysc.handle,
        in_dim / 32 * m,
        &oc.handle,
        out_dim,
        in_dim,
        m,
        kind,
        0usize,
        0usize,
        0usize,
    );
    out
}
/// `v_mad_i32_i24` costs more in field arithmetic than it saves (measured 276
/// against 339 GFLOP/s on gfx803). [iq3s_expert_mm_packed_at] keeps the
/// packed variant for the record.
#[allow(clippy::too_many_arguments)]
pub fn iq3s_expert_mm_at(
    w: Tensor<1>,
    w_words: usize,
    w_base: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    out_base: usize,
    y_base: usize,
) -> Tensor<1> {
    iq3s_expert_mm_path(
        crate::ops::iq3s::Path::Portable,
        w,
        w_words,
        w_base,
        y,
        ys,
        out,
        out_dim,
        in_dim,
        m,
        out_base,
        y_base,
    )
}

/// [iq3s_expert_mm_at] with the two-rows-per-operand `v_mad_i32_i24` dot; needs
/// the rocm backend.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
pub fn iq3s_expert_mm_packed_at(
    w: Tensor<1>,
    w_words: usize,
    w_base: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    out_base: usize,
    y_base: usize,
) -> Tensor<1> {
    iq3s_expert_mm_path(
        crate::ops::iq3s::Path::Packed,
        w,
        w_words,
        w_base,
        y,
        ys,
        out,
        out_dim,
        in_dim,
        m,
        out_base,
        y_base,
    )
}

#[allow(clippy::too_many_arguments)]
fn iq3s_expert_mm_path(
    path: crate::ops::iq3s::Path,
    w: Tensor<1>,
    w_words: usize,
    w_base: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    out_base: usize,
    y_base: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "iq3s weight");
    let yc = cube_of(&y, "iq3s input");
    let ysc = cube_of(&ys, "iq3s scale");
    let oc = cube_of(&out, "iq3s output");
    crate::ops::iq3s::launch(
        &oc.client,
        &wc.handle,
        w_words,
        &yc.handle,
        in_dim * m,
        &ysc.handle,
        in_dim / 32 * m,
        &oc.handle,
        out_dim * m,
        out_dim,
        in_dim,
        m,
        w_base,
        y_base,
        y_base / 32,
        out_base,
        path,
    );
    out
}
#[allow(clippy::too_many_arguments)]
pub fn matmul_mm_lds_at(
    kind: u32,
    w: Tensor<1>,
    w_words: usize,
    w_base: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    out_base: usize,
    y_base: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "mm lds weight");
    let yc = cube_of(&y, "mm lds input");
    let ysc = cube_of(&ys, "mm lds scale");
    let oc = cube_of(&out, "mm lds output");
    crate::matmul_lds_launch(
        &oc.client,
        &wc.handle,
        w_words,
        &yc.handle,
        in_dim * m,
        &ysc.handle,
        in_dim / 32 * m,
        &oc.handle,
        out_dim,
        in_dim,
        m,
        kind,
        w_base,
        out_base,
        y_base,
    );
    out
}

/// One routed Elastic expert's batched matmul over its pair list.
#[allow(clippy::too_many_arguments)]
pub fn matmul_eq_grouped(
    kind: u32,
    w: Tensor<1>,
    w_words: usize,
    scale: Tensor<1>,
    scale_len: usize,
    scale_base1: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    pairs: Tensor<1>,
    pairs_len: usize,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "grouped weight");
    let sc = cube_of(&scale, "grouped row scale");
    let yc = cube_of(&y, "grouped input");
    let ysc = cube_of(&ys, "grouped scale");
    let pc = cube_of(&pairs, "grouped pairs");
    let oc = cube_of(&out, "grouped output");
    Ops::matmul_eq_grouped(
        &oc.client,
        format(kind),
        &wc.handle,
        w_words,
        &sc.handle,
        scale_len,
        scale_base1,
        &yc.handle,
        &ysc.handle,
        &pc.handle,
        pairs_len,
        &oc.handle,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        m_pairs,
        w_base,
        by_pair,
        n_used,
    );
    out
}

/// One routed expert's batched Q4_K matmul over its pair list.
#[allow(clippy::too_many_arguments)]
pub fn matmul_q4k_grouped(
    w: Tensor<1>,
    w_words: usize,
    y: Tensor<1>,
    ys: Tensor<1>,
    pairs: Tensor<1>,
    pairs_len: usize,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) -> Tensor<1> {
    let wc = cube_of(&w, "grouped weight");
    let yc = cube_of(&y, "grouped input");
    let ysc = cube_of(&ys, "grouped scale");
    let pc = cube_of(&pairs, "grouped pairs");
    let oc = cube_of(&out, "grouped output");
    Ops::matmul_q4k_grouped(
        &oc.client,
        &wc.handle,
        w_words,
        &yc.handle,
        &ysc.handle,
        &pc.handle,
        pairs_len,
        &oc.handle,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        m_pairs,
        w_base,
        by_pair,
        n_used,
    );
    out
}

/// Batched hyper-connection RMS norm + Q8 quantize over a chunk.
#[allow(clippy::too_many_arguments)]
pub fn hc_rms_norm_q8_batch(
    x: Tensor<1>,
    norm: Tensor<1>,
    out: Tensor<1>,
    y: Tensor<1>,
    ys: Tensor<1>,
    count: usize,
    hc: usize,
    ne: usize,
    eps: f32,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let xc = cube_of(&x, "hc_rms_norm_q8_batch x");
    let nc = cube_of(&norm, "hc_rms_norm_q8_batch norm");
    let oc = cube_of(&out, "hc_rms_norm_q8_batch out");
    let yc = cube_of(&y, "hc_rms_norm_q8_batch y");
    let ysc = cube_of(&ys, "hc_rms_norm_q8_batch ys");
    Ops::hc_rms_norm_q8_batch(
        &oc.client,
        &xc.handle,
        &nc.handle,
        &oc.handle,
        &yc.handle,
        &ysc.handle,
        count,
        hc,
        ne,
        eps,
    );
    (out, y, ys)
}

pub fn hc_gate_sum_batch(
    xn: Tensor<1>,
    gate: Tensor<1>,
    out: Tensor<1>,
    count: usize,
    hc: usize,
    ne: usize,
    scale: f32,
) -> Tensor<1> {
    let xc = cube_of(&xn, "hc_gate_sum_batch xn");
    let gc = cube_of(&gate, "hc_gate_sum_batch gate");
    let oc = cube_of(&out, "hc_gate_sum_batch out");
    Ops::hc_gate_sum_batch(
        &oc.client, &xc.handle, &gc.handle, &oc.handle, count, hc, ne, scale,
    );
    out
}

pub fn hc_combine_batch(
    res: Tensor<1>,
    sub: Tensor<1>,
    inject: Tensor<1>,
    count: usize,
    hc: usize,
    ne: usize,
    inv_hc: f32,
) -> Tensor<1> {
    let rc = cube_of(&res, "hc_combine_batch res");
    let sc = cube_of(&sub, "hc_combine_batch sub");
    let ic = cube_of(&inject, "hc_combine_batch inject");
    Ops::hc_combine_batch(
        &rc.client, &rc.handle, &sc.handle, &ic.handle, count, hc, ne, inv_hc,
    );
    res
}

#[allow(clippy::too_many_arguments)]
pub fn rms_norm_heads_batch(
    x: Tensor<1>,
    w: Tensor<1>,
    out: Tensor<1>,
    count: usize,
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    row_stride: usize,
    eps: f32,
) -> Tensor<1> {
    let xc = cube_of(&x, "rms_norm_heads_batch x");
    let wc = cube_of(&w, "rms_norm_heads_batch w");
    let oc = cube_of(&out, "rms_norm_heads_batch out");
    Ops::rms_norm_heads_batch(
        &oc.client, &xc.handle, &wc.handle, &oc.handle, count, n_heads, dim, in_stride, row_stride,
        eps,
    );
    out
}

#[allow(clippy::too_many_arguments)]
pub fn rope_tail_apply_batch(
    x: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    count: usize,
    freq_base: f32,
) -> Tensor<1> {
    let xc = cube_of(&x, "rope_tail_apply_batch x");
    Ops::rope_tail_apply_batch(
        &xc.client, &xc.handle, n_heads, head_dim, rope_dim, start, count, freq_base,
    );
    x
}

#[allow(clippy::too_many_arguments)]
pub fn rope_apply_batch(
    x: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    count: usize,
    freq_base: f32,
) -> Tensor<1> {
    let xc = cube_of(&x, "rope_apply_batch x");
    Ops::rope_apply_batch(
        &xc.client, &xc.handle, n_heads, head_dim, rope_dim, start, count, freq_base,
    );
    x
}

pub fn attn_gate_batch(
    attn: Tensor<1>,
    qfull: Tensor<1>,
    out: Tensor<1>,
    count: usize,
    n_heads: usize,
    head_dim: usize,
) -> Tensor<1> {
    let ac = cube_of(&attn, "attn_gate_batch attn");
    let qc = cube_of(&qfull, "attn_gate_batch qfull");
    let oc = cube_of(&out, "attn_gate_batch out");
    Ops::attn_gate_batch(
        &oc.client, &ac.handle, &qc.handle, &oc.handle, count, n_heads, head_dim,
    );
    out
}

#[allow(clippy::too_many_arguments)]
pub fn kv_store_chunk(
    k: Tensor<1>,
    v: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    pos0: usize,
    row: usize,
    count: usize,
    capacity: usize,
) -> (Tensor<1>, Tensor<1>) {
    let kc = cube_of(&k, "kv_store_chunk k");
    let vc = cube_of(&v, "kv_store_chunk v");
    let kcc = cube_of(&kcache, "kv_store_chunk kcache");
    let vcc = cube_of(&vcache, "kv_store_chunk vcache");
    Ops::kv_store_chunk(
        &kcc.client,
        &kc.handle,
        &vc.handle,
        &kcc.handle,
        &vcc.handle,
        pos0,
        row,
        count,
        capacity,
    );
    (kcache, vcache)
}

pub fn gated_add_batch(
    routed: Tensor<1>,
    shared: Tensor<1>,
    glyph: Tensor<1>,
    count: usize,
    ne: usize,
) -> Tensor<1> {
    let rc = cube_of(&routed, "gated_add_batch routed");
    let sc = cube_of(&shared, "gated_add_batch shared");
    let gc = cube_of(&glyph, "gated_add_batch glyph");
    Ops::gated_add_batch(&rc.client, &rc.handle, &sc.handle, &gc.handle, count, ne);
    routed
}

pub fn routed_combine(
    routed: Tensor<1>,
    pair_out: Tensor<1>,
    weights: Tensor<1>,
    count: usize,
    ne: usize,
    n_used: usize,
) -> Tensor<1> {
    let rc = cube_of(&routed, "routed_combine routed");
    let pc = cube_of(&pair_out, "routed_combine pair_out");
    let wc = cube_of(&weights, "routed_combine weights");
    Ops::routed_combine(
        &rc.client, &rc.handle, &pc.handle, &wc.handle, count, ne, n_used,
    );
    routed
}

pub fn kq_fma(
    kind: u32,
    w: Tensor<1>,
    a: Tensor<1>,
    out: Tensor<1>,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) -> Tensor<1> {
    float(Dispatch::kq_fma(
        kind,
        w.into_dispatch(),
        a.into_dispatch(),
        out.into_dispatch(),
        out_dim,
        in_dim,
        m,
    ))
}

pub fn kv_store(
    k: Tensor<1>,
    v: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    pos: usize,
    n_kv: usize,
    head_dim: usize,
    ctx: usize,
) -> (Tensor<1>, Tensor<1>) {
    let (kcache, vcache) = Dispatch::kv_store(
        k.into_dispatch(),
        v.into_dispatch(),
        kcache.into_dispatch(),
        vcache.into_dispatch(),
        pos,
        n_kv,
        head_dim,
        ctx,
    );
    (float(kcache), float(vcache))
}

pub fn attn_scores(
    q: Tensor<1>,
    kcache: Tensor<1>,
    scores: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
) -> Tensor<1> {
    float(Dispatch::attn_scores(
        q.into_dispatch(),
        kcache.into_dispatch(),
        scores.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        seq_len,
        ctx,
        scale,
        t0,
    ))
}

pub fn attn_softmax(
    scores: Tensor<1>,
    n_heads: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
) -> Tensor<1> {
    float(Dispatch::attn_softmax(
        scores.into_dispatch(),
        n_heads,
        seq_len,
        ctx,
        t0,
    ))
}

pub fn attn_output(
    scores: Tensor<1>,
    vcache: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
) -> Tensor<1> {
    float(Dispatch::attn_output(
        scores.into_dispatch(),
        vcache.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        seq_len,
        ctx,
        t0,
    ))
}

/// Paged attention scores: keys addressed through `table` (logical block ->
/// physical slot), `ctx` is the capacity in tokens (`slots * block_tokens`).
pub fn attn_scores_paged(
    q: Tensor<1>,
    kcache: Tensor<1>,
    scores: Tensor<1>,
    table: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
    block_tokens: usize,
) -> Tensor<1> {
    float(Dispatch::attn_scores_paged(
        q.into_dispatch(),
        kcache.into_dispatch(),
        scores.into_dispatch(),
        table.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        seq_len,
        ctx,
        scale,
        t0,
        block_tokens,
    ))
}

/// Paged attention output: `scores * vcache` through `table`.
pub fn attn_output_paged(
    scores: Tensor<1>,
    vcache: Tensor<1>,
    out: Tensor<1>,
    table: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
    block_tokens: usize,
) -> Tensor<1> {
    float(Dispatch::attn_output_paged(
        scores.into_dispatch(),
        vcache.into_dispatch(),
        out.into_dispatch(),
        table.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        seq_len,
        ctx,
        t0,
        block_tokens,
    ))
}

pub fn attn_cubek(
    q: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
) -> Result<Tensor<1>, String> {
    if seq_len == 0 || n_kv == 0 || head_dim == 0 {
        return Err("cubek attention needs a non-empty cache".into());
    }
    if !n_heads.is_multiple_of(n_kv) {
        return Err(format!(
            "query heads {n_heads} are not a multiple of kv heads {n_kv}"
        ));
    }
    Ok(float(Dispatch::attn_cubek(
        q.into_dispatch(),
        kcache.into_dispatch(),
        vcache.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        seq_len,
        scale,
    )))
}

pub fn attn_cubek_prefill(
    q: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    n_queries: usize,
    seq_len: usize,
    scale: f32,
) -> Result<Tensor<1>, String> {
    if n_queries == 0 || n_queries > seq_len {
        return Err(format!(
            "prefill attention wants 1..=seq_len queries, got {n_queries} of {seq_len}"
        ));
    }
    if n_kv == 0 || head_dim == 0 {
        return Err("cubek attention needs a non-empty cache".into());
    }
    if !n_heads.is_multiple_of(n_kv) {
        return Err(format!(
            "query heads {n_heads} are not a multiple of kv heads {n_kv}"
        ));
    }
    Ok(float(Dispatch::attn_cubek_prefill(
        q.into_dispatch(),
        kcache.into_dispatch(),
        vcache.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        n_kv,
        head_dim,
        n_queries,
        seq_len,
        scale,
    )))
}

/// [`attn_cubek_prefill`] with a caller-owned cubek scratch, so a prefill of
/// many chunks and layers does not allocate a fresh workspace per call.
#[allow(clippy::too_many_arguments)]
pub fn attn_cubek_prefill_cached(
    q: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    n_queries: usize,
    seq_len: usize,
    scale: f32,
    scratch: &mut crate::attention::DecodeScratch,
) -> Result<Tensor<1>, String> {
    let qc = cube_of(&q, "attn prefill q");
    let kc = cube_of(&kcache, "attn prefill kcache");
    let vc = cube_of(&vcache, "attn prefill vcache");
    let oc = cube_of(&out, "attn prefill out");
    Ops::attn_cubek_prefill(
        &oc.client, &qc.handle, &kc.handle, &vc.handle, &oc.handle, n_heads, n_kv, head_dim,
        n_queries, seq_len, scale, scratch,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn attn_flash_prefill(
    q: Tensor<1>,
    kcache: Tensor<1>,
    vcache: Tensor<1>,
    khost: Tensor<1>,
    vhost: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    n_kv: usize,
    gpu_rows: usize,
    seq_len: usize,
    n_queries: usize,
    scale: f32,
) -> Result<Tensor<1>, String> {
    if n_queries == 0 || n_queries > seq_len {
        return Err(format!(
            "prefill attention wants 1..=seq_len queries, got {n_queries} of {seq_len}"
        ));
    }
    if gpu_rows > seq_len {
        return Err(format!(
            "flash prefill gpu rows {gpu_rows} exceed seq {seq_len}"
        ));
    }
    if n_heads != n_kv * 4 {
        return Err(format!(
            "flash prefill wants 4 query heads per kv head, got {n_heads}/{n_kv}"
        ));
    }
    let qc = cube_of(&q, "flash prefill q");
    let kc = cube_of(&kcache, "flash prefill kcache");
    let vc = cube_of(&vcache, "flash prefill vcache");
    let khc = cube_of(&khost, "flash prefill khost");
    let vhc = cube_of(&vhost, "flash prefill vhost");
    let oc = cube_of(&out, "flash prefill out");
    Ops::flash_prefill(
        &oc.client,
        &qc.handle,
        &kc.handle,
        &vc.handle,
        &khc.handle,
        &vhc.handle,
        &oc.handle,
        n_heads,
        n_kv,
        gpu_rows,
        seq_len,
        n_queries,
        scale,
    );
    Ok(out)
}

pub fn attn_gate(
    attn: Tensor<1>,
    qfull: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    head_dim: usize,
) -> Tensor<1> {
    float(Dispatch::attn_gate(
        attn.into_dispatch(),
        qfull.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        head_dim,
    ))
}

pub fn l2norm_heads(
    x: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    dim: usize,
    eps: f32,
    scale: f32,
) -> Tensor<1> {
    float(Dispatch::l2norm_heads(
        x.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        dim,
        eps,
        scale,
    ))
}

pub fn conv1d_silu(
    qkv: Tensor<1>,
    ring: Tensor<1>,
    wconv: Tensor<1>,
    qout: Tensor<1>,
    kout: Tensor<1>,
    vout: Tensor<1>,
    pos: usize,
    channels: usize,
    key_dim: usize,
) -> (Tensor<1>, Tensor<1>, Tensor<1>, Tensor<1>) {
    let (qout, kout, vout, ring) = Dispatch::conv1d_silu(
        qkv.into_dispatch(),
        ring.into_dispatch(),
        wconv.into_dispatch(),
        qout.into_dispatch(),
        kout.into_dispatch(),
        vout.into_dispatch(),
        pos,
        channels,
        key_dim,
    );
    (float(qout), float(kout), float(vout), float(ring))
}

pub fn gdn_gates(
    beta_in: Tensor<1>,
    alpha_in: Tensor<1>,
    dt_bias: Tensor<1>,
    a: Tensor<1>,
    decay: Tensor<1>,
    beta: Tensor<1>,
    n_heads: usize,
) -> (Tensor<1>, Tensor<1>) {
    let (decay, beta) = Dispatch::gdn_gates(
        beta_in.into_dispatch(),
        alpha_in.into_dispatch(),
        dt_bias.into_dispatch(),
        a.into_dispatch(),
        decay.into_dispatch(),
        beta.into_dispatch(),
        n_heads,
    );
    (float(decay), float(beta))
}

pub fn gdn_step(
    q: Tensor<1>,
    k: Tensor<1>,
    v: Tensor<1>,
    state: Tensor<1>,
    out: Tensor<1>,
    decay: Tensor<1>,
    beta: Tensor<1>,
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
) -> (Tensor<1>, Tensor<1>) {
    let (state, out) = Dispatch::gdn_step(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        state.into_dispatch(),
        out.into_dispatch(),
        decay.into_dispatch(),
        beta.into_dispatch(),
        n_v_heads,
        n_k_heads,
        head_dim,
    );
    (float(state), float(out))
}

pub fn gdn_norm(
    y: Tensor<1>,
    inv: Tensor<1>,
    weight: Tensor<1>,
    z: Tensor<1>,
    out: Tensor<1>,
    n_heads: usize,
    dim: usize,
    eps: f32,
    gate_sigmoid: u32,
) -> Tensor<1> {
    float(Dispatch::gdn_norm(
        y.into_dispatch(),
        inv.into_dispatch(),
        weight.into_dispatch(),
        z.into_dispatch(),
        out.into_dispatch(),
        n_heads,
        dim,
        eps,
        gate_sigmoid,
    ))
}

pub fn gdn_chunk(
    qkv: Tensor<1>,
    z: Tensor<1>,
    beta_in: Tensor<1>,
    alpha_in: Tensor<1>,
    ring: Tensor<1>,
    wconv: Tensor<1>,
    dt_bias: Tensor<1>,
    a: Tensor<1>,
    state: Tensor<1>,
    norm_w: Tensor<1>,
    out: Tensor<1>,
    start: usize,
    count: usize,
    channels: usize,
    key_dim: usize,
    n_v_heads: usize,
    eps: f32,
    qscale: f32,
    gate_sigmoid: u32,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
    let (state, out, ring) = Dispatch::gdn_chunk(
        qkv.into_dispatch(),
        z.into_dispatch(),
        beta_in.into_dispatch(),
        alpha_in.into_dispatch(),
        ring.into_dispatch(),
        wconv.into_dispatch(),
        dt_bias.into_dispatch(),
        a.into_dispatch(),
        state.into_dispatch(),
        norm_w.into_dispatch(),
        out.into_dispatch(),
        start,
        count,
        channels,
        key_dim,
        n_v_heads,
        eps,
        qscale,
        gate_sigmoid,
    );
    (float(state), float(out), float(ring))
}

pub fn gdn_regroup(
    src: Tensor<1>,
    dst: Tensor<1>,
    rows: usize,
    hd: usize,
    nk: usize,
    rep: usize,
) -> Tensor<1> {
    float(Dispatch::gdn_regroup(
        src.into_dispatch(),
        dst.into_dispatch(),
        rows,
        hd,
        nk,
        rep,
    ))
}

pub fn embed_q6k(
    ids: Tensor<1>,
    ids_len: usize,
    idx: usize,
    w: Tensor<1>,
    w_words: usize,
    out: Tensor<1>,
    dim: usize,
) -> Tensor<1> {
    float(Dispatch::embed_q6k(
        ids.into_dispatch(),
        ids_len,
        idx,
        w.into_dispatch(),
        w_words,
        out.into_dispatch(),
        dim,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn embed_q6k_batch(
    ids: Tensor<1>,
    ids_len: usize,
    start: usize,
    w: Tensor<1>,
    w_words: usize,
    out: Tensor<1>,
    dim: usize,
    n_tokens: usize,
) -> Tensor<1> {
    let ic = cube_of(&ids, "embed_q6k_batch ids");
    let wc = cube_of(&w, "embed_q6k_batch weight");
    let oc = cube_of(&out, "embed_q6k_batch out");
    Ops::embed_q6k_batch(
        &oc.client, &ic.handle, ids_len, start, &wc.handle, w_words, &oc.handle, dim, n_tokens,
    );
    out
}

#[allow(clippy::too_many_arguments)]
pub fn embed_q2_batch(
    kind: u32,
    ids: Tensor<1>,
    ids_len: usize,
    start: usize,
    w: Tensor<1>,
    w_words: usize,
    out: Tensor<1>,
    dim: usize,
    n_tokens: usize,
) -> Tensor<1> {
    let ic = cube_of(&ids, "embed_q2_batch ids");
    let wc = cube_of(&w, "embed_q2_batch weight");
    let oc = cube_of(&out, "embed_q2_batch out");
    Ops::embed_q2_batch(
        &oc.client,
        format(kind),
        &ic.handle,
        ids_len,
        start,
        &wc.handle,
        w_words,
        &oc.handle,
        dim,
        n_tokens,
    );
    out
}

pub fn embed_q2(
    kind: u32,
    ids: Tensor<1>,
    ids_len: usize,
    idx: usize,
    w: Tensor<1>,
    w_words: usize,
    out: Tensor<1>,
    dim: usize,
) -> Tensor<1> {
    float(Dispatch::embed_q2(
        kind,
        ids.into_dispatch(),
        ids_len,
        idx,
        w.into_dispatch(),
        w_words,
        out.into_dispatch(),
        dim,
    ))
}

#[cfg(test)]
mod tests {
    use super::swiglu;
    use burn::tensor::{Device, DeviceKind, Tensor};

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn swiglu_matches_the_host_formula() {
        let device = Device::vulkan(DeviceKind::DefaultDevice);
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let got = swiglu(
            Tensor::<1>::from_data(gate, &device),
            Tensor::<1>::from_data(up, &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32 buffer");

        for ((g, u), y) in gate.iter().zip(up).zip(got) {
            let expect = g * (1.0 / (1.0 + (-g).exp())) * u;
            assert!(
                (y - expect).abs() < 1e-5,
                "swiglu({g}, {u}) = {y}, host {expect}"
            );
        }
    }

    #[test]
    fn swiglu_on_flex_matches_the_host_formula() {
        let device = Device::flex();
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let got = swiglu(
            Tensor::<1>::from_data(gate, &device),
            Tensor::<1>::from_data(up, &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32 buffer");

        for ((g, u), y) in gate.iter().zip(up).zip(got) {
            let expect = g * (1.0 / (1.0 + (-g).exp())) * u;
            assert!(
                (y - expect).abs() < 1e-5,
                "swiglu({g}, {u}) = {y}, host {expect}"
            );
        }
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn flex_copy_matches_the_vulkan_kernel() {
        let flex = Device::flex();
        let vulkan = Device::vulkan(DeviceKind::DefaultDevice);
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let on_flex = swiglu(
            Tensor::<1>::from_data(gate, &flex),
            Tensor::<1>::from_data(up, &flex),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("flex f32");
        let on_vulkan = swiglu(
            Tensor::<1>::from_data(gate, &flex).to_device(&vulkan),
            Tensor::<1>::from_data(up, &flex).to_device(&vulkan),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("vulkan f32");
        for (a, b) in on_flex.iter().zip(on_vulkan) {
            assert!((a - b).abs() < 1e-5, "flex {a} vulkan {b}");
        }
    }
}
