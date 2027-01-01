//! Elementwise, routing, and utility kernels.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use super::{arg, grid};

#[cube(launch)]
fn add_inplace(buf: &mut [f32], delta: &[f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        buf[i] += delta[i];
    }
}

#[cube(launch)]
fn axpy(acc: &mut [f32], src: &[f32], weight: f32, n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        acc[i] += weight * src[i];
    }
}

#[cube(launch)]
fn axpy_rows(acc: &mut [f32], src: &[f32], weights: &[f32], n_exp: usize, rows: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < rows {
        let mut sum = 0.0f32;
        for e in 0..n_exp {
            sum += weights[e] * src[e * rows + i];
        }
        acc[i] += sum;
    }
}

#[cube(launch)]
fn gated_add(routed: &mut [f32], shared: &[f32], glyph: &[f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let s = 1.0f32 / (1.0f32 + (-glyph[0]).exp());
        routed[i] += s * shared[i];
    }
}

#[cube(launch)]
fn gated_add_batch(routed: &mut [f32], shared: &[f32], glyph: &[f32], count: usize, ne: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < count * ne {
        let tok = i / ne;
        let s = 1.0f32 / (1.0f32 + (-glyph[tok]).exp());
        routed[i] += s * shared[i];
    }
}

#[cube(launch)]
fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let g = gate[i];
        out[i] = g / (1.0f32 + (-g).exp()) * up[i];
    }
}

/// `out = gelu(gate) * up`, the tanh form of the gelu that Gemma uses.
#[cube(launch)]
fn gelu_mul(gate: &[f32], up: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let g = gate[i];
        let inner = 0.7978845608028654f32 * (g + 0.044715f32 * g * g * g);
        // tanh(x) = 1 - 2 / (exp(2x) + 1), which avoids a tanh builtin the device may lack.
        let t = 1.0f32 - 2.0f32 / ((2.0f32 * inner).exp() + 1.0f32);
        out[i] = 0.5f32 * g * (1.0f32 + t) * up[i];
    }
}

/// `out = x * factor` over the first `n` elements.
#[cube(launch)]
fn scale_into(x: &[f32], out: &mut [f32], factor: f32, n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] = x[i] * factor;
    }
}

/// `out = x * table[offset .. offset + n]`, the per-layer embedding slice.
#[cube(launch)]
fn mul_slice(x: &[f32], table: &[f32], out: &mut [f32], n: usize, offset: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] = x[i] * table[offset + i];
    }
}

#[cube(launch)]
fn routed_combine(
    routed: &mut [f32],
    pair_out: &[f32],
    weights: &[f32],
    count: usize,
    ne: usize,
    n_used: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < count * ne {
        let tok = i / ne;
        let j = i % ne;
        let mut sum = 0.0f32;
        for e in 0..n_used {
            let p = tok * n_used + e;
            sum += weights[p] * pair_out[p * ne + j];
        }
        routed[i] = sum;
    }
}

/// On-device top-k over router logits, with shift-softmax weights. Ties go to
/// the lower expert index. Up to 7 experts are excluded across rounds.
#[cube(launch)]
#[allow(clippy::erasing_op)]
fn routed_topk(logits: &[f32], sel: &mut [f32], wt: &mut [f32], n: usize, k: usize) {
    let lane = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if lane == 0usize {
        let mut p0: i32 = lane as i32 * 0 - 1;
        let mut p1: i32 = lane as i32 * 0 - 1;
        let mut p2: i32 = lane as i32 * 0 - 1;
        let mut p3: i32 = lane as i32 * 0 - 1;
        let mut p4: i32 = lane as i32 * 0 - 1;
        let mut p5: i32 = lane as i32 * 0 - 1;
        let mut p6: i32 = lane as i32 * 0 - 1;
        let mut top = logits[0];
        let mut r: usize = lane;
        while r < k {
            let mut bi: i32 = lane as i32 * 0 - 1;
            let mut bv = logits[lane * 0usize];
            let mut i: usize = lane;
            while i < n {
                let v = logits[i];
                let ii = i as i32;
                let mut excluded = false;
                if r > 0usize && p0 == ii {
                    excluded = true;
                }
                if r > 1usize && p1 == ii {
                    excluded = true;
                }
                if r > 2usize && p2 == ii {
                    excluded = true;
                }
                if r > 3usize && p3 == ii {
                    excluded = true;
                }
                if r > 4usize && p4 == ii {
                    excluded = true;
                }
                if r > 5usize && p5 == ii {
                    excluded = true;
                }
                if r > 6usize && p6 == ii {
                    excluded = true;
                }
                if !excluded && v > bv {
                    bv = v;
                    bi = ii;
                }
                i += 1usize;
            }
            if r == 0usize {
                p0 = bi;
                top = bv;
            }
            if r == 1usize {
                p1 = bi;
            }
            if r == 2usize {
                p2 = bi;
            }
            if r == 3usize {
                p3 = bi;
            }
            if r == 4usize {
                p4 = bi;
            }
            if r == 5usize {
                p5 = bi;
            }
            if r == 6usize {
                p6 = bi;
            }
            sel[r] = bi as f32;
            wt[r] = (bv - top).exp();
            r += 1usize;
        }
        let mut sum = wt[lane * 0usize] * 0.0f32;
        let mut j: usize = lane;
        while j < k {
            sum += wt[j];
            j += 1usize;
        }
        let inv = 1.0f32 / sum;
        let mut j: usize = lane;
        while j < k {
            wt[j] *= inv;
            j += 1usize;
        }
    }
}

#[cube(launch)]
fn head_gather_scale(
    lo: &[f32],
    hi: &[f32],
    perm: &[u32],
    scale: &[f32],
    out: &mut [f32],
    lo_rows: usize,
    n_vocab: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_vocab {
        let src = perm[i] as usize;
        let v = if src < lo_rows {
            lo[src]
        } else {
            hi[src - lo_rows]
        };
        out[i] = v * scale[src];
    }
}

#[cube(launch)]
fn argmax1(logits: &[f32], vals: &mut [f32], idxs: &mut [u32], n: usize, chunks: usize) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c < chunks {
        let mut best = logits[c];
        let mut bi = u32::cast_from(c);
        let mut j = c + chunks;
        while j < n {
            let v = logits[j];
            if v > best {
                best = v;
                bi = u32::cast_from(j);
            }
            j += chunks;
        }
        vals[c] = best;
        idxs[c] = bi;
    }
}

#[cube(launch)]
fn argmax2(vals: &[f32], idxs: &[u32], tok_out: &mut [u32], chunks: usize) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c == 0usize {
        let mut best = vals[0];
        let mut bi = idxs[0];
        for j in 1..chunks {
            let v = vals[j];
            if v > best {
                best = v;
                bi = idxs[j];
            }
        }
        tok_out[0] = bi;
    }
}

#[cube(launch)]
fn set_id(ids: &mut [u32], pos: usize, val: u32) {
    if UNIT_POS_X == 0u32 {
        ids[pos] = val;
    }
}

#[cube(launch)]
fn copy_f32(src: &[f32], dst: &mut [f32], src_off: usize, dst_off: usize, n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        dst[dst_off + i] = src[src_off + i];
    }
}

#[cube(launch)]
fn zero_fill(buf: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        buf[i] = 0.0f32;
    }
}

impl super::Ops {
    pub fn add_inplace(client: &Client, buf: &Handle, delta: &Handle, n: usize) {
        let (count, block) = grid(n);
        add_inplace::launch(client, count, block, arg(buf, n), arg(delta, n), n);
    }

    pub fn axpy(client: &Client, acc: &Handle, src: &Handle, weight: f32, n: usize) {
        let (count, block) = grid(n);
        axpy::launch(client, count, block, arg(acc, n), arg(src, n), weight, n);
    }

    pub fn axpy_rows(
        client: &Client,
        acc: &Handle,
        src: &Handle,
        weights: &Handle,
        n_exp: usize,
        rows: usize,
    ) {
        let (count, block) = grid(rows);
        axpy_rows::launch(
            client,
            count,
            block,
            arg(acc, rows),
            arg(src, n_exp * rows),
            arg(weights, n_exp),
            n_exp,
            rows,
        );
    }

    pub fn gated_add(client: &Client, routed: &Handle, shared: &Handle, glyph: &Handle, n: usize) {
        let (count, block) = grid(n);
        gated_add::launch(
            client,
            count,
            block,
            arg(routed, n),
            arg(shared, n),
            arg(glyph, 1),
            n,
        );
    }

    pub fn gated_add_batch(
        client: &Client,
        routed: &Handle,
        shared: &Handle,
        glyph: &Handle,
        count: usize,
        ne: usize,
    ) {
        let (grid_count, block) = grid(count * ne);
        gated_add_batch::launch(
            client,
            grid_count,
            block,
            arg(routed, count * ne),
            arg(shared, count * ne),
            arg(glyph, count),
            count,
            ne,
        );
    }

    pub fn swiglu(client: &Client, gate: &Handle, up: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);
        swiglu::launch(
            client,
            count,
            block,
            arg(gate, n),
            arg(up, n),
            arg(out, n),
            n,
        );
    }

    pub fn gelu_mul(client: &Client, gate: &Handle, up: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);
        gelu_mul::launch(
            client,
            count,
            block,
            arg(gate, n),
            arg(up, n),
            arg(out, n),
            n,
        );
    }

    pub fn scale_into(client: &Client, x: &Handle, out: &Handle, factor: f32, n: usize) {
        let (count, block) = grid(n);
        scale_into::launch(client, count, block, arg(x, n), arg(out, n), factor, n);
    }

    pub fn mul_slice(
        client: &Client,
        x: &Handle,
        table: &Handle,
        out: &Handle,
        n: usize,
        offset: usize,
    ) {
        let (count, block) = grid(n);
        mul_slice::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(table, offset + n),
            arg(out, n),
            n,
            offset,
        );
    }

    pub fn routed_topk(
        client: &Client,
        logits: &Handle,
        sel: &Handle,
        wt: &Handle,
        n: usize,
        k: usize,
    ) {
        let (count, block) = grid(k.max(1));
        routed_topk::launch(
            client,
            count,
            block,
            arg(logits, n),
            arg(sel, k),
            arg(wt, k),
            n,
            k,
        );
    }

    pub fn routed_combine(
        client: &Client,
        routed: &Handle,
        pair_out: &Handle,
        weights: &Handle,
        count: usize,
        ne: usize,
        n_used: usize,
    ) {
        let (grid_count, block) = grid(count * ne);
        routed_combine::launch(
            client,
            grid_count,
            block,
            arg(routed, count * ne),
            arg(pair_out, count * n_used * ne),
            arg(weights, count * n_used),
            count,
            ne,
            n_used,
        );
    }

    pub fn head_gather_scale(
        client: &Client,
        lo: &Handle,
        hi: &Handle,
        perm: &Handle,
        scale: &Handle,
        out: &Handle,
        lo_rows: usize,
        n_vocab: usize,
    ) {
        let (count, block) = grid(n_vocab);
        head_gather_scale::launch(
            client,
            count,
            block,
            arg(lo, lo_rows),
            arg(hi, 0),
            arg(perm, n_vocab),
            arg(scale, 0),
            arg(out, n_vocab),
            lo_rows,
            n_vocab,
        );
    }

    pub fn argmax(
        client: &Client,
        logits: &Handle,
        vals: &Handle,
        idxs: &Handle,
        tok_out: &Handle,
        n: usize,
        chunks: usize,
    ) {
        let (count, block) = grid(chunks);
        argmax1::launch(
            client,
            count,
            block,
            arg(logits, n),
            arg(vals, chunks),
            arg(idxs, chunks),
            n,
            chunks,
        );
        argmax2::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            arg(vals, chunks),
            arg(idxs, chunks),
            arg(tok_out, 1),
            chunks,
        );
    }

    pub fn set_id(client: &Client, ids: &Handle, ids_len: usize, pos: usize, val: u32) {
        set_id::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            arg(ids, ids_len),
            pos,
            val,
        );
    }

    pub fn hadamard(
        client: &Client,
        x: &Handle,
        signs: &Handle,
        rows: usize,
        width: usize,
        block: usize,
        signs_after: bool,
    ) {
        crate::hadamard::hadamard(client, x, signs, rows, width, block, signs_after);
    }

    pub fn gdn_regroup(
        client: &Client,
        src: &Handle,
        dst: &Handle,
        rows: usize,
        hd: usize,
        nk: usize,
        rep: usize,
    ) {
        crate::hadamard::regroup(client, src, dst, rows, hd, nk, rep);
    }

    pub fn copy_f32(
        client: &Client,
        src: &Handle,
        src_off: usize,
        dst: &Handle,
        dst_off: usize,
        n: usize,
    ) {
        let (count, block) = grid(n);
        copy_f32::launch(
            client,
            count,
            block,
            arg(src, src_off + n),
            arg(dst, dst_off + n),
            src_off,
            dst_off,
            n,
        );
    }

    pub fn zero(client: &Client, buf: &Handle, n: usize) {
        let (count, block) = grid(n);
        zero_fill::launch(client, count, block, arg(buf, n), n);
    }
}
