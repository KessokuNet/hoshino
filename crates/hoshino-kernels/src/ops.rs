// Device kernels for the Qwen3.5 forward pass (raw cubecl on Vulkan/WGPU).
#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use cubecl_common::device::ServiceId;
use hoshino_num::blocks::{
    VALUES, iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid, iq3xxs_grid, ksigns_iq2xs,
};
use hoshino_num::{
    QuantFormat, eq_slice_dot, eq_slice_dot4, iq1_s_chunk, iq1_s_chunk4, iq2_s_chunk, iq2_s_chunk4,
    iq2_xs_chunk, iq2_xs_chunk4, iq2_xxs_chunk, iq2_xxs_chunk4, iq3_s_chunk, iq3_s_chunk4,
    iq3_xxs_chunk, iq3_xxs_chunk4, iq4_nl_chunk, iq4_xs_chunk, iq4_xs_chunk4, load_pq2_slice,
    load_q4_0_word, load_q4k_chunk, load_q5k_chunk, load_q6k_word, load_q8_0_word, p5_slice_dot,
    store_pq2_slice, t3_slice_dot, u27_slice_dot, u81_slice_dot,
};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Rows a single matvec workgroup computes: one 64-lane plane per row, four
/// planes per workgroup so the CU can hold more waves (gfx803 caps workgroups
/// per CU at 16, which leaves a 64-lane workgroup at 40% occupancy).
const ROWS_PER_GROUP: usize = 4;

/// Output rows each lane accumulates at once.
///
/// The matvec is not limited by weight bandwidth (a weights-only kernel
/// reaches the 218 GB/s roofline) but by the activation reads: one
/// `dwordx4` activation load per wave touches 64 different cache lines and
/// uses 16 bytes of each, so the activation stream costs ~21x the cache-line
/// traffic of the weights. Reading each activation vector once and using it
/// against two rows halves that; R=4 needs 64 VGPRs and starts hurting the
/// 2560-input shapes, so two is the safe width.
const ROWS_PER_LANE: usize = 2;

/// Tokens one prefill workgroup dots a weight chunk against before dropping it.
/// Four is enough to reuse the unpacked tile across the 256-token grid without
/// the extra accumulators of holding the whole chunk in registers.
const TOKENS_PER_TILE: usize = 4;

// Every quantized weight tensor is addressed as 32-bit words (`&[u32]`): on
// gfx803 a byte index into a storage buffer lowers to a scalar load plus shift
// per byte, and the decode path is bandwidth bound. One 64-lane unit (a GCN
// wavefront) per output row: lane `l` takes q-words `l`, `l + 64`, ... and the
// `hoshino_num` word type turns each into its 8 elements, so the row needs no
// shared memory and no per-lane overfetch.

#[cube(launch)]
pub fn matvec_q4k(
    w: &[Vector<u32, Const<4>>],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        // Clamp the second row so a trailing odd row reuses the last one
        // instead of reading past the tensor.
        let row2 = if row + 1usize < out_dim {
            row + 1usize
        } else {
            row
        };
        let nb = in_dim / 256usize;
        let base0 = row * nb * 9usize;
        let base1 = row2 * nb * 9usize;
        let chunk = lane % 8usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let wd0 = load_q4k_chunk(w, base0 + b * 9usize, chunk);
            let wd1 = load_q4k_chunk(w, base1 + b * 9usize, chunk);
            acc0 += wd0.dot_q8(y, ys, b * 256usize, b * 8usize);
            acc1 += wd1.dot_q8(y, ys, b * 256usize, b * 8usize);
            b += 8usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_q5k(
    w: &[Vector<u32, Const<4>>],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        // Clamp the second row so a trailing odd row reuses the last one
        // instead of reading past the tensor.
        let row2 = if row + 1usize < out_dim {
            row + 1usize
        } else {
            row
        };
        let nb = in_dim / 256usize;
        let base0 = row * nb * 11usize;
        let base1 = row2 * nb * 11usize;
        let chunk = lane % 8usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let wd0 = load_q5k_chunk(w, base0 + b * 11usize, chunk);
            let wd1 = load_q5k_chunk(w, base1 + b * 11usize, chunk);
            acc0 += wd0.dot_q8(y, ys, b * 256usize, b * 8usize);
            acc1 += wd1.dot_q8(y, ys, b * 256usize, b * 8usize);
            b += 8usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_q6k(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let base0 = row * nb * 210usize;
        let base1 = row2 * nb * 210usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 32usize {
            let blk = wi / 32usize;
            let wi0 = wi % 32usize;
            let blk_off = blk * 210usize;
            acc0 +=
                load_q6k_word(w, base0 + blk_off, wi0).dot_q8(y, ys, blk * 256usize, blk * 8usize);
            acc1 +=
                load_q6k_word(w, base1 + blk_off, wi0).dot_q8(y, ys, blk * 256usize, blk * 8usize);
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_q8_0(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 34usize;
        let base1 = row2 * nb * 34usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 8usize {
            let b = wi / 8usize;
            let wi0 = wi % 8usize;
            let blk_off = b * 34usize;
            acc0 += load_q8_0_word(w, base0 + blk_off, wi0).dot_q8(y, ys, b * 32usize, b);
            acc1 += load_q8_0_word(w, base1 + blk_off, wi0).dot_q8(y, ys, b * 32usize, b);
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_q4_0(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 18usize;
        let base1 = row2 * nb * 18usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 4usize {
            let b = wi / 4usize;
            let wi0 = wi % 4usize;
            let blk_off = b * 18usize;
            acc0 += load_q4_0_word(w, base0 + blk_off, wi0).dot_q8(y, ys, b * 32usize, b);
            acc1 += load_q4_0_word(w, base1 + blk_off, wi0).dot_q8(y, ys, b * 32usize, b);
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
/// Q2_0 (group 64, 18 bytes) and PQ2_0 (group 128, 34 bytes). `elems` and
/// `block_bytes` are the only difference; both dots are the 2-bit plane select.
pub fn matvec_q2bits(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    elems: usize,
    block_bytes: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let blk = b * block_bytes;
            let x = b * elems;
            let s = b * slices + si;
            acc0 += load_pq2_slice(w, base0 + blk, si).dot_q8(y, ys, x, s);
            acc1 += load_pq2_slice(w, base1 + blk, si).dot_q8(y, ys, x, s);
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

/// Prefill GEMM for Q2_0 and PQ2_0. A lane loads each 32-code slice once and
/// dots it against [`TOKENS_PER_TILE`] tokens, so the packed row is not read
/// again per token.
#[cube(launch)]
pub fn matmul_q2bits(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    elems: usize,
    block_bytes: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let scales = in_dim / 32usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        let mut b2 = 0.0f32;
        let mut b3 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let blk = b * block_bytes;
            let s0 = load_pq2_slice(w, base0 + blk, si);
            let s1 = load_pq2_slice(w, base1 + blk, si);
            let xoff = b * elems;
            let soff = b * slices + si;
            if t0 < m {
                a0 += s0.dot_q8(y, ys, t0 * in_dim + xoff, t0 * scales + soff);
                b0 += s1.dot_q8(y, ys, t0 * in_dim + xoff, t0 * scales + soff);
            }
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += s0.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
                b1 += s1.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += s0.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
                b2 += s1.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += s0.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
                b3 += s1.dot_q8(y, ys, t * in_dim + xoff, t * scales + soff);
            }
            wi += 64usize;
        }
        let ra0 = plane_sum(a0);
        let ra1 = plane_sum(a1);
        let ra2 = plane_sum(a2);
        let ra3 = plane_sum(a3);
        let rb0 = plane_sum(b0);
        let rb1 = plane_sum(b1);
        let rb2 = plane_sum(b2);
        let rb3 = plane_sum(b3);
        if lane == 0usize {
            if t0 < m {
                out[t0 * out_dim + row] = ra0;
                out[t0 * out_dim + row2] = rb0;
            }
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = ra1;
                out[t * out_dim + row2] = rb1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = ra2;
                out[t * out_dim + row2] = rb2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = ra3;
                out[t * out_dim + row2] = rb3;
            }
        }
    }
}

/// One embedding row. `elems` / `block_bytes` select Q2_0 or PQ2_0.
#[cube(launch)]
pub fn embed_q2bits(
    ids: &[u32],
    idx: usize,
    w: &[u32],
    out: &mut [f32],
    dim: usize,
    elems: usize,
    block_bytes: usize,
) {
    let slice = CUBE_POS_X as usize * 64usize + UNIT_POS_X as usize;
    let nslice = dim / 32usize;
    if slice < nslice {
        let row = ids[idx] as usize;
        let per = elems / 32usize;
        let b = slice / per;
        let si = slice % per;
        let nb = dim / elems;
        let base = row * nb * block_bytes + b * block_bytes;
        store_pq2_slice(load_pq2_slice(w, base, si), out, b * elems);
    }
}

#[cube(launch)]
pub fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * ROWS_PER_GROUP
        + tid / 64usize;
    if row < out_dim {
        let rowbase = row * in_dim;
        let mut acc = 0.0f32;
        let mut e = lane;
        while e < in_dim {
            acc += w[rowbase + e] * x[e];
            e += 64usize;
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            out[row] = s;
        }
    }
}

#[cube(launch)]
pub fn embed_q6k(ids: &[u32], idx: usize, w: &[u32], out: &mut [f32], dim: usize) {
    // one thread per q-word: 32 q-words per 256-element block
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < dim / 8usize {
        let row = ids[idx] as usize;
        let nb = dim / 256usize;
        let b = i / 32usize;
        let wd = load_q6k_word(w, row * nb * 210usize + b * 210usize, i % 32usize);
        wd.store(out, b * 256usize);
    }
}

/// Batched quantized matmul. A workgroup owns two output rows and a tile of
/// [`TOKENS_PER_TILE`] tokens: the weight chunk is loaded once and dotted
/// against every live token in the tile. Prefill therefore does not reload
/// the row per token, and nothing writes a dequantized weight tensor.
#[cube(launch)]
pub fn matmul_q4k(
    w: &[Vector<u32, Const<4>>],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let base0 = row * nb * 9usize;
        let base1 = row2 * nb * 9usize;
        let chunk = lane % 8usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let wd0 = load_q4k_chunk(w, base0 + b * 9usize, chunk);
            let wd1 = load_q4k_chunk(w, base1 + b * 9usize, chunk);
            let koff = b * 256usize;
            let soff = b * 8usize;
            let stride = in_dim / 32usize;
            a0 += wd0.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            c0 += wd1.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c1 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c2 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c3 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = u3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q5k(
    w: &[Vector<u32, Const<4>>],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let base0 = row * nb * 11usize;
        let base1 = row2 * nb * 11usize;
        let chunk = lane % 8usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let wd0 = load_q5k_chunk(w, base0 + b * 11usize, chunk);
            let wd1 = load_q5k_chunk(w, base1 + b * 11usize, chunk);
            let koff = b * 256usize;
            let soff = b * 8usize;
            let stride = in_dim / 32usize;
            a0 += wd0.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            c0 += wd1.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c1 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c2 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c3 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = u3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q6k(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let base0 = row * nb * 210usize;
        let base1 = row2 * nb * 210usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut wi = lane;
        let stride = in_dim / 32usize;
        while wi < nb * 32usize {
            let blk = wi / 32usize;
            let wi0 = wi % 32usize;
            let blk_off = blk * 210usize;
            let wd0 = load_q6k_word(w, base0 + blk_off, wi0);
            let wd1 = load_q6k_word(w, base1 + blk_off, wi0);
            let koff = blk * 256usize;
            let soff = blk * 8usize;
            a0 += wd0.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            c0 += wd1.dot_q8(y, ys, t0 * in_dim + koff, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c1 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c2 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += wd0.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
                c3 += wd1.dot_q8(y, ys, t * in_dim + koff, t * stride + soff);
            }
            wi += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = u3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q8_0(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 34usize;
        let base1 = row2 * nb * 34usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 8usize {
            let b = wi / 8usize;
            let wi0 = wi % 8usize;
            let blk_off = b * 34usize;
            let wd0 = load_q8_0_word(w, base0 + blk_off, wi0);
            let wd1 = load_q8_0_word(w, base1 + blk_off, wi0);
            let koff = b * 32usize;
            a0 += wd0.dot_q8(y, ys, t0 * in_dim + koff, t0 * nb + b);
            c0 += wd1.dot_q8(y, ys, t0 * in_dim + koff, t0 * nb + b);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c1 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c2 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c3 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            wi += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = u3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q4_0(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 18usize;
        let base1 = row2 * nb * 18usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 4usize {
            let b = wi / 4usize;
            let wi0 = wi % 4usize;
            let blk_off = b * 18usize;
            let wd0 = load_q4_0_word(w, base0 + blk_off, wi0);
            let wd1 = load_q4_0_word(w, base1 + blk_off, wi0);
            let koff = b * 32usize;
            a0 += wd0.dot_q8(y, ys, t0 * in_dim + koff, t0 * nb + b);
            c0 += wd1.dot_q8(y, ys, t0 * in_dim + koff, t0 * nb + b);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c1 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c2 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += wd0.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
                c3 += wd1.dot_q8(y, ys, t * in_dim + koff, t * nb + b);
            }
            wi += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = u3;
            }
        }
    }
}

/// Batched IQ matmul (prefill GEMM): the 4-token tile of [`matmul_q4k`], with
/// each 32-weight IQ chunk decoded once and dotted against every live token.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matmul_iq(
    w: &[u32],
    grid64: &[u32],
    grid32: &[u32],
    signs: &[u32],
    vals: &[f32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
    block_bytes: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let chunk = lane % 8usize;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let t1 = if t0 + 1usize < m {
            t0 + 1usize
        } else {
            m - 1usize
        };
        let t2 = if t0 + 2usize < m {
            t0 + 2usize
        } else {
            m - 1usize
        };
        let t3 = if t0 + 3usize < m {
            t0 + 3usize
        } else {
            m - 1usize
        };
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let off = b * 256usize + chunk * 32usize;
            let (p0, p1, p2, p3) = iq_chunk_dot4(
                w,
                base0 + b * block_bytes,
                chunk,
                y,
                ys,
                t0 * in_dim + off,
                t1 * in_dim + off,
                t2 * in_dim + off,
                t3 * in_dim + off,
                kind,
                grid64,
                grid32,
                signs,
                vals,
            );
            a0 += p0;
            a1 += p1;
            a2 += p2;
            a3 += p3;
            let (q0, q1, q2, q3) = iq_chunk_dot4(
                w,
                base1 + b * block_bytes,
                chunk,
                y,
                ys,
                t0 * in_dim + off,
                t1 * in_dim + off,
                t2 * in_dim + off,
                t3 * in_dim + off,
                kind,
                grid64,
                grid32,
                signs,
                vals,
            );
            c0 += q0;
            c1 += q1;
            c2 += q2;
            c3 += q3;
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                out[t1 * out_dim + row] = s1;
                out[t1 * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                out[t2 * out_dim + row] = s2;
                out[t2 * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                out[t3 * out_dim + row] = s3;
                out[t3 * out_dim + row2] = u3;
            }
        }
    }
}

/// Batched BF16 matmul on the 4-token tile, dotting Q8 activations the way
/// [`matvec_bf16`] does for decode.
#[cube(launch)]
pub fn matmul_bf16(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 16usize;
        let base1 = row2 * nb * 16usize;
        let t1 = if t0 + 1usize < m {
            t0 + 1usize
        } else {
            m - 1usize
        };
        let t2 = if t0 + 2usize < m {
            t0 + 2usize
        } else {
            m - 1usize
        };
        let t3 = if t0 + 3usize < m {
            t0 + 3usize
        } else {
            m - 1usize
        };
        let chunk = lane % 8usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let woff = b * 16usize + chunk * 2usize;
            let p = w[base0 + woff];
            let q = w[base0 + woff + 1usize];
            let f0 = f32::reinterpret(p << 16u32);
            let f1 = f32::reinterpret(p & 0xFFFF0000u32);
            let f2 = f32::reinterpret(q << 16u32);
            let f3 = f32::reinterpret(q & 0xFFFF0000u32);
            let r = w[base1 + woff];
            let s = w[base1 + woff + 1usize];
            let g0 = f32::reinterpret(r << 16u32);
            let g1 = f32::reinterpret(r & 0xFFFF0000u32);
            let g2 = f32::reinterpret(s << 16u32);
            let g3 = f32::reinterpret(s & 0xFFFF0000u32);
            let v0 = y[t0 * (in_dim / 4usize) + b * 8usize + chunk];
            let v1 = y[t1 * (in_dim / 4usize) + b * 8usize + chunk];
            let v2 = y[t2 * (in_dim / 4usize) + b * 8usize + chunk];
            let v3 = y[t3 * (in_dim / 4usize) + b * 8usize + chunk];
            let scale0 = ys[t0 * nb + b];
            let scale1 = ys[t1 * nb + b];
            let scale2 = ys[t2 * nb + b];
            let scale3 = ys[t3 * nb + b];
            a0 += scale0
                * (f0 * f32::cast_from(v0.extract(0usize))
                    + f1 * f32::cast_from(v0.extract(1usize))
                    + f2 * f32::cast_from(v0.extract(2usize))
                    + f3 * f32::cast_from(v0.extract(3usize)));
            a1 += scale1
                * (f0 * f32::cast_from(v1.extract(0usize))
                    + f1 * f32::cast_from(v1.extract(1usize))
                    + f2 * f32::cast_from(v1.extract(2usize))
                    + f3 * f32::cast_from(v1.extract(3usize)));
            a2 += scale2
                * (f0 * f32::cast_from(v2.extract(0usize))
                    + f1 * f32::cast_from(v2.extract(1usize))
                    + f2 * f32::cast_from(v2.extract(2usize))
                    + f3 * f32::cast_from(v2.extract(3usize)));
            a3 += scale3
                * (f0 * f32::cast_from(v3.extract(0usize))
                    + f1 * f32::cast_from(v3.extract(1usize))
                    + f2 * f32::cast_from(v3.extract(2usize))
                    + f3 * f32::cast_from(v3.extract(3usize)));
            c0 += scale0
                * (g0 * f32::cast_from(v0.extract(0usize))
                    + g1 * f32::cast_from(v0.extract(1usize))
                    + g2 * f32::cast_from(v0.extract(2usize))
                    + g3 * f32::cast_from(v0.extract(3usize)));
            c1 += scale1
                * (g0 * f32::cast_from(v1.extract(0usize))
                    + g1 * f32::cast_from(v1.extract(1usize))
                    + g2 * f32::cast_from(v1.extract(2usize))
                    + g3 * f32::cast_from(v1.extract(3usize)));
            c2 += scale2
                * (g0 * f32::cast_from(v2.extract(0usize))
                    + g1 * f32::cast_from(v2.extract(1usize))
                    + g2 * f32::cast_from(v2.extract(2usize))
                    + g3 * f32::cast_from(v2.extract(3usize)));
            c3 += scale3
                * (g0 * f32::cast_from(v3.extract(0usize))
                    + g1 * f32::cast_from(v3.extract(1usize))
                    + g2 * f32::cast_from(v3.extract(2usize))
                    + g3 * f32::cast_from(v3.extract(3usize)));
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                out[t1 * out_dim + row] = s1;
                out[t1 * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                out[t2 * out_dim + row] = s2;
                out[t2 * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                out[t3 * out_dim + row] = s3;
                out[t3 * out_dim + row2] = u3;
            }
        }
    }
}

/// Batched F32 matmul on the 4-token tile, f32 activations. The F32 weights
/// (router, shared-expert gate scalar) stay on the f32 path in decode, so the
/// batched path does too.
#[cube(launch)]
pub fn matmul_f32(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize, m: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let t1 = if t0 + 1usize < m {
            t0 + 1usize
        } else {
            m - 1usize
        };
        let t2 = if t0 + 2usize < m {
            t0 + 2usize
        } else {
            m - 1usize
        };
        let t3 = if t0 + 3usize < m {
            t0 + 3usize
        } else {
            m - 1usize
        };
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut e = lane;
        while e < in_dim {
            let w0 = w[row * in_dim + e];
            let w1 = w[row2 * in_dim + e];
            a0 += w0 * x[t0 * in_dim + e];
            a1 += w0 * x[t1 * in_dim + e];
            a2 += w0 * x[t2 * in_dim + e];
            a3 += w0 * x[t3 * in_dim + e];
            c0 += w1 * x[t0 * in_dim + e];
            c1 += w1 * x[t1 * in_dim + e];
            c2 += w1 * x[t2 * in_dim + e];
            c3 += w1 * x[t3 * in_dim + e];
            e += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = u0;
            if t0 + 1usize < m {
                out[t1 * out_dim + row] = s1;
                out[t1 * out_dim + row2] = u1;
            }
            if t0 + 2usize < m {
                out[t2 * out_dim + row] = s2;
                out[t2 * out_dim + row2] = u2;
            }
            if t0 + 3usize < m {
                out[t3 * out_dim + row] = s3;
                out[t3 * out_dim + row2] = u3;
            }
        }
    }
}

/// Batched IQ matmul for one routed expert: each live pair `p` in
/// `pairs[pair_start..pair_start + n_tokens]` multiplies the expert's weight
/// (at word `w_base` in `w`) by activation row `p / 8` (gate/up, keyed by
/// token) or `p` (down, keyed by pair) and writes output row `p`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matmul_iq_grouped(
    w: &[u32],
    grid64: &[u32],
    grid32: &[u32],
    signs: &[u32],
    vals: &[f32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    pairs: &[u32],
    out: &mut [f32],
    w_base: usize,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    kind: u32,
    block_bytes: usize,
    by_pair: u32,
    n_used: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < n_tokens {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let chunk = lane % 8usize;
        let base0 = w_base + row * nb * block_bytes;
        let base1 = w_base + row2 * nb * block_bytes;
        let last = pair_start + n_tokens - 1usize;
        let p0 = usize::cast_from(pairs[pair_start + t0]);
        let p1 = usize::cast_from(
            pairs[if pair_start + t0 + 1usize <= last {
                pair_start + t0 + 1usize
            } else {
                last
            }],
        );
        let p2 = usize::cast_from(
            pairs[if pair_start + t0 + 2usize <= last {
                pair_start + t0 + 2usize
            } else {
                last
            }],
        );
        let p3 = usize::cast_from(
            pairs[if pair_start + t0 + 3usize <= last {
                pair_start + t0 + 3usize
            } else {
                last
            }],
        );
        let (r0, r1, r2, r3) = if by_pair == 0u32 {
            (p0 / n_used, p1 / n_used, p2 / n_used, p3 / n_used)
        } else {
            (p0, p1, p2, p3)
        };
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let off = b * 256usize + chunk * 32usize;
            let (q0, q1, q2, q3) = iq_chunk_dot4(
                w,
                base0 + b * block_bytes,
                chunk,
                y,
                ys,
                r0 * in_dim + off,
                r1 * in_dim + off,
                r2 * in_dim + off,
                r3 * in_dim + off,
                kind,
                grid64,
                grid32,
                signs,
                vals,
            );
            a0 += q0;
            a1 += q1;
            a2 += q2;
            a3 += q3;
            let (u0, u1, u2, u3) = iq_chunk_dot4(
                w,
                base1 + b * block_bytes,
                chunk,
                y,
                ys,
                r0 * in_dim + off,
                r1 * in_dim + off,
                r2 * in_dim + off,
                r3 * in_dim + off,
                kind,
                grid64,
                grid32,
                signs,
                vals,
            );
            c0 += u0;
            c1 += u1;
            c2 += u2;
            c3 += u3;
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(c0);
        let v1 = plane_sum(c1);
        let v2 = plane_sum(c2);
        let v3 = plane_sum(c3);
        if lane == 0usize {
            out[p0 * out_dim + row] = s0;
            out[p0 * out_dim + row2] = v0;
            if t0 + 1usize < n_tokens {
                out[p1 * out_dim + row] = s1;
                out[p1 * out_dim + row2] = v1;
            }
            if t0 + 2usize < n_tokens {
                out[p2 * out_dim + row] = s2;
                out[p2 * out_dim + row2] = v2;
            }
            if t0 + 3usize < n_tokens {
                out[p3 * out_dim + row] = s3;
                out[p3 * out_dim + row2] = v3;
            }
        }
    }
}

/// Batched Q4_K matmul for one routed expert, the grouped counterpart of
/// [`matmul_q4k`] with pair indirection.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matmul_q4k_grouped(
    w: &[Vector<u32, Const<4>>],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    pairs: &[u32],
    out: &mut [f32],
    w_base: usize,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    by_pair: u32,
    n_used: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < n_tokens {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let chunk = lane % 8usize;
        let base0 = w_base + row * nb * 9usize;
        let base1 = w_base + row2 * nb * 9usize;
        let last = pair_start + n_tokens - 1usize;
        let p0 = usize::cast_from(pairs[pair_start + t0]);
        let p1 = usize::cast_from(
            pairs[if pair_start + t0 + 1usize <= last {
                pair_start + t0 + 1usize
            } else {
                last
            }],
        );
        let p2 = usize::cast_from(
            pairs[if pair_start + t0 + 2usize <= last {
                pair_start + t0 + 2usize
            } else {
                last
            }],
        );
        let p3 = usize::cast_from(
            pairs[if pair_start + t0 + 3usize <= last {
                pair_start + t0 + 3usize
            } else {
                last
            }],
        );
        let (r0, r1, r2, r3) = if by_pair == 0u32 {
            (p0 / n_used, p1 / n_used, p2 / n_used, p3 / n_used)
        } else {
            (p0, p1, p2, p3)
        };
        let stride = in_dim / 32usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let wd0 = load_q4k_chunk(w, base0 + b * 9usize, chunk);
            let wd1 = load_q4k_chunk(w, base1 + b * 9usize, chunk);
            let koff = b * 256usize;
            let soff = b * 8usize;
            a0 += wd0.dot_q8(y, ys, r0 * in_dim + koff, r0 * stride + soff);
            a1 += wd0.dot_q8(y, ys, r1 * in_dim + koff, r1 * stride + soff);
            a2 += wd0.dot_q8(y, ys, r2 * in_dim + koff, r2 * stride + soff);
            a3 += wd0.dot_q8(y, ys, r3 * in_dim + koff, r3 * stride + soff);
            c0 += wd1.dot_q8(y, ys, r0 * in_dim + koff, r0 * stride + soff);
            c1 += wd1.dot_q8(y, ys, r1 * in_dim + koff, r1 * stride + soff);
            c2 += wd1.dot_q8(y, ys, r2 * in_dim + koff, r2 * stride + soff);
            c3 += wd1.dot_q8(y, ys, r3 * in_dim + koff, r3 * stride + soff);
            b += 8usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let u0 = plane_sum(c0);
        let u1 = plane_sum(c1);
        let u2 = plane_sum(c2);
        let u3 = plane_sum(c3);
        if lane == 0usize {
            out[p0 * out_dim + row] = s0;
            out[p0 * out_dim + row2] = u0;
            if t0 + 1usize < n_tokens {
                out[p1 * out_dim + row] = s1;
                out[p1 * out_dim + row2] = u1;
            }
            if t0 + 2usize < n_tokens {
                out[p2 * out_dim + row] = s2;
                out[p2 * out_dim + row2] = u2;
            }
            if t0 + 3usize < n_tokens {
                out[p3 * out_dim + row] = s3;
                out[p3 * out_dim + row2] = u3;
            }
        }
    }
}

/// Dispatches one 32-weight IQ chunk's 4-token dot to its codec.
#[cube]
#[allow(clippy::too_many_arguments)]
fn iq_chunk_dot4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    kind: u32,
    grid64: &[u32],
    grid32: &[u32],
    signs: &[u32],
    vals: &[f32],
) -> (f32, f32, f32, f32) {
    match kind {
        16u32 => iq2_xxs_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64, signs),
        17u32 => iq2_xs_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64, signs),
        18u32 => iq3_xxs_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid32, signs),
        19u32 => iq1_s_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64),
        21u32 => iq3_s_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid32),
        22u32 => iq2_s_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64),
        _ => iq4_xs_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, vals),
    }
}

/// Per-head RMS norm: one 64-lane plane per head, so the hidden vector is
/// normalized by a wavefront instead of one thread walking `dim` serially
/// (which cost ~1 ms per call for hidden = 2560).
#[cube(launch)]
pub fn rms_norm_heads(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    eps: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * in_stride;
        let obase = h * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            out[obase + i] = x[base + i] * inv * w[i];
            i += 64usize;
        }
    }
}

/// Per-head L2 norm followed by a fixed scale: one 64-lane plane per head.
#[cube(launch)]
pub fn l2norm_heads(x: &[f32], out: &mut [f32], n_heads: usize, dim: usize, eps: f32, scale: f32) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = scale / f32::sqrt(sum + eps);
        let mut i = lane;
        while i < dim {
            out[base + i] = x[base + i] * inv;
            i += 64usize;
        }
    }
}

/// Per-stream RMS norm of a hyper-connection residual: one 64-lane plane per
/// stream, scaled by that stream's slice of `norm`.
#[cube(launch)]
pub fn hc_rms_norm(x: &[f32], norm: &[f32], out: &mut [f32], hc: usize, ne: usize, eps: f32) {
    let s = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if s < hc {
        let base = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
            i += 64usize;
        }
    }
}

/// Per-stream RMS norm and the Q8 quantize of its output in one launch: the
/// mix's normalized residual is used both as f32 (gate sum) and as Q8 (the
/// packed lo/inject matvecs).
#[cube(launch)]
pub fn hc_rms_norm_q8(
    x: &[f32],
    norm: &[f32],
    out: &mut [f32],
    y: &mut [i32],
    ys: &mut [f32],
    hc: usize,
    ne: usize,
    eps: f32,
) {
    let s = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if s < hc {
        let base = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
            i += 64usize;
        }
        sync_cube();
        let blocks = ne / 32usize;
        let mut blk = lane;
        while blk < blocks {
            let b0 = base + blk * 32usize;
            let mut amax = 0.0f32;
            for j in 0..32usize {
                let a = f32::abs(out[b0 + j]);
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0f32;
            let invd = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            for j in 0..32usize {
                let v = out[b0 + j] * invd;
                let r = if v >= 0.0f32 { v + 0.5f32 } else { v - 0.5f32 };
                y[b0 + j] = i32::cast_from(r);
            }
            ys[(base / 32usize) + blk] = d;
            blk += 64usize;
        }
    }
}

/// `buf[i] = silu(buf[i] * scale)` in place, for the low-rank bottleneck.
#[cube(launch)]
pub fn hc_lo_act(buf: &mut [f32], scale: f32, n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        let v = buf[i] * scale;
        buf[i] = v / (1.0f32 + f32::exp(-v));
    }
}

/// `out[i] = scale * sum_s xn[s, i] * sigmoid(gate[s, i])`: the gated mean of
/// the streams that collapses the widened residual.
#[cube(launch)]
pub fn hc_gate_sum(xn: &[f32], gate: &[f32], out: &mut [f32], hc: usize, ne: usize, scale: f32) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < ne {
        let mut acc = 0.0f32;
        for s in 0..hc {
            let base = s * ne + i;
            let g = gate[base];
            acc += xn[base] / (1.0f32 + f32::exp(-g));
        }
        out[i] = acc * scale;
    }
}

/// `res[s, i] += sub[i] * 2 * sigmoid(inject[s] * inv_hc)`: the combine that
/// scatters a sublayer output back over every stream.
#[cube(launch)]
pub fn hc_combine(res: &mut [f32], sub: &[f32], inject: &[f32], hc: usize, ne: usize, inv_hc: f32) {
    let idx = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if idx < hc * ne {
        let s = idx / ne;
        let i = idx % ne;
        let g = inject[s] * inv_hc;
        res[idx] += sub[i] * 2.0f32 / (1.0f32 + f32::exp(-g));
    }
}

// ---- prefill batch kernels: the per-token ops above over a token chunk ----

/// Batched [`hc_rms_norm_q8`]: one cube per (token, stream).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn hc_rms_norm_q8_batch(
    x: &[f32],
    norm: &[f32],
    out: &mut [f32],
    y: &mut [i32],
    ys: &mut [f32],
    count: usize,
    hc: usize,
    ne: usize,
    eps: f32,
) {
    let idx = CUBE_POS_X as usize;
    let tok = idx / hc;
    let s = idx % hc;
    let lane = UNIT_POS_X as usize;
    if tok < count {
        let base = tok * hc * ne + s * ne;
        let nbase = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[nbase + i];
            i += 64usize;
        }
        sync_cube();
        let blocks = ne / 32usize;
        let mut blk = lane;
        while blk < blocks {
            let b0 = base + blk * 32usize;
            let mut amax = 0.0f32;
            for j in 0..32usize {
                let a = f32::abs(out[b0 + j]);
                if a > amax {
                    amax = a;
                }
            }
            let d = amax / 127.0f32;
            let invd = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            for j in 0..32usize {
                let v = out[b0 + j] * invd;
                let r = if v >= 0.0f32 { v + 0.5f32 } else { v - 0.5f32 };
                y[b0 + j] = i32::cast_from(r);
            }
            ys[base / 32usize + blk] = d;
            blk += 64usize;
        }
    }
}

/// Batched [`hc_gate_sum`]: `out[t, i] = scale * sum_s xn[t, s, i] * sigmoid(gate[t, s, i])`.
#[cube(launch)]
pub fn hc_gate_sum_batch(
    xn: &[f32],
    gate: &[f32],
    out: &mut [f32],
    count: usize,
    hc: usize,
    ne: usize,
    scale: f32,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < count * ne {
        let tok = i / ne;
        let j = i % ne;
        let base = tok * hc * ne + j;
        let mut acc = 0.0f32;
        for s in 0..hc {
            let p = base + s * ne;
            let g = gate[p];
            acc += xn[p] / (1.0f32 + f32::exp(-g));
        }
        out[i] = acc * scale;
    }
}

/// Batched [`hc_combine`]: `res[t, s, i] += sub[t, i] * 2 * sigmoid(inject[t, s] * inv_hc)`.
#[cube(launch)]
pub fn hc_combine_batch(
    res: &mut [f32],
    sub: &[f32],
    inject: &[f32],
    count: usize,
    hc: usize,
    ne: usize,
    inv_hc: f32,
) {
    let idx = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if idx < count * hc * ne {
        let tok = idx / (hc * ne);
        let rem = idx % (hc * ne);
        let s = rem / ne;
        let i = rem % ne;
        let g = inject[tok * hc + s] * inv_hc;
        res[idx] += sub[tok * ne + i] * 2.0f32 / (1.0f32 + f32::exp(-g));
    }
}

/// Batched [`rms_norm_heads`]: one cube per (token, head). `row_stride` is
/// the input elements per token (for the interleaved q/gate tensor it is
/// `n_heads * in_stride`).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_heads_batch(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    row_stride: usize,
    eps: f32,
) {
    let h_all = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h_all < count * n_heads {
        let tok = h_all / n_heads;
        let h = h_all % n_heads;
        let base = tok * row_stride + h * in_stride;
        let obase = h_all * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            out[obase + i] = x[base + i] * inv * w[i];
            i += 64usize;
        }
    }
}

/// Batched [`rope_tail_apply`]: token `t` rotates at position `start + t`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn rope_tail_apply_batch(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    count: usize,
    freq_base: f32,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let per_tok = n_heads * pairs;
    let total = count * per_tok;
    if i < total {
        let tok = i / per_tok;
        let rem = i % per_tok;
        let h = rem / pairs;
        let p = rem % pairs;
        let nope = head_dim - rope_dim;
        let base = (tok * n_heads + h) * head_dim + nope + 2usize * p;
        let pos = start + tok;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base];
        let x1 = x[base + 1usize];
        x[base] = x0 * c - x1 * s;
        x[base + 1usize] = x0 * s + x1 * c;
    }
}

/// Batched [`attn_gate`] over a chunk: `out[t, h, d] = attn[t, h, d] * sigmoid(gate[t, h, d])`.
#[cube(launch)]
pub fn attn_gate_batch(
    attn: &[f32],
    qfull: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let q_rows = n_heads * head_dim;
    let total = count * q_rows;
    if i < total {
        let tok = i / q_rows;
        let rem = i % q_rows;
        let h = rem / head_dim;
        let d = rem % head_dim;
        let g = qfull[tok * 2usize * q_rows + h * 2usize * head_dim + head_dim + d];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

/// Writes `count` rows of a chunk into the flat KV cache at `pos0`.
#[cube(launch)]
pub fn kv_store_chunk(
    k: &[f32],
    v: &[f32],
    kcache: &mut [f32],
    vcache: &mut [f32],
    pos0: usize,
    row: usize,
    count: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < count * row {
        let off = pos0 * row + i;
        kcache[off] = k[i];
        vcache[off] = v[i];
    }
}

/// Batched shared-expert gate: `routed[t, i] += sigmoid(glyph[t]) * shared[t, i]`.
#[cube(launch)]
pub fn gated_add_batch(routed: &mut [f32], shared: &[f32], glyph: &[f32], count: usize, ne: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < count * ne {
        let tok = i / ne;
        let g = glyph[tok];
        let s = 1.0f32 / (1.0f32 + (-g).exp());
        routed[i] += s * shared[i];
    }
}

/// Weighted sum over routed pair outputs: `routed[t, i] = sum_e w[t, e] * pair[(t * n_used + e), i]`.
#[cube(launch)]
pub fn routed_combine(
    routed: &mut [f32],
    pair_out: &[f32],
    weights: &[f32],
    count: usize,
    ne: usize,
    n_used: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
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

#[cube(launch)]
pub fn add_inplace(buf: &mut [f32], delta: &[f32], n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        buf[i] += delta[i];
    }
}

#[cube(launch)]
pub fn axpy(acc: &mut [f32], src: &[f32], weight: f32, n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        acc[i] += weight * src[i];
    }
}

/// Weighted sum of `n_exp` expert output rows in one launch:
/// `acc[i] += sum_e w[e] * src[e * rows + i]`. Replaces one `axpy` launch per
/// routed expert.
#[cube(launch)]
pub fn axpy_rows(acc: &mut [f32], src: &[f32], weights: &[f32], n_exp: usize, rows: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < rows {
        let mut sum = 0.0f32;
        for e in 0..n_exp {
            sum += weights[e] * src[e * rows + i];
        }
        acc[i] += sum;
    }
}

/// On-device top-k over router logits. Lane 0 does the `k` argmax rounds
/// serially (256 experts x 8 rounds is ~2k reads, nothing next to a matvec);
/// the eight picks live in eight scalars, ties go to the lower expert index
/// so selection matches the host `route()` ordering. `sel` holds the picks as
/// f32 values, `wt` the shift-softmax values over the selected set,
/// renormalized by [`routed_norm`]. The host readback shrinks from
/// `n_expert` logits to `2k` numbers and the sort never leaves the device.
/// Loop counters start from the lane/runtime position (expand-typed), the
/// cube frontend's rule for mutable counters in `while` loops.
#[cube(launch)]
#[allow(clippy::erasing_op)]
pub fn routed_topk(logits: &[f32], sel: &mut [f32], wt: &mut [f32], n: usize, k: usize) {
    let lane = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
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
        // Renormalize over the selected set in the same lane: one launch for
        // top-k and the softmax norm together.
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

/// routed + sigmoid(glyph[0]) * shared, the shared-expert gate folded into the
/// last add so the FFN output never needs a readback to compute it.
#[cube(launch)]
pub fn gated_add(routed: &mut [f32], shared: &[f32], glyph: &[f32], n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        let g = glyph[0];
        let s = 1.0f32 / (1.0f32 + (-g).exp());
        routed[i] += s * shared[i];
    }
}

#[cube(launch)]
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32], n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        let g = gate[i];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = g * sig * up[i];
    }
}

#[cube(launch)]
pub fn rope_apply(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let total = n_heads * pairs;
    if i < total {
        let h = i / pairs;
        let p = i % pairs;
        let base = h * head_dim;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base + p];
        let x1 = x[base + p + pairs];
        x[base + p] = x0 * c - x1 * s;
        x[base + p + pairs] = x0 * s + x1 * c;
    }
}

/// Tail-layout RoPE (qwen4exp): adjacent pairs at the tail of each head,
/// `[nope, rope)` with pair `p` at `nope + 2p`, `nope + 2p + 1`. Same theta
/// schedule as [`rope_apply`]; the pairing/offset differ, so the kernels
/// stay separate rather than sharing a wrong-layout rotation.
#[cube(launch)]
pub fn rope_tail_apply(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let total = n_heads * pairs;
    if i < total {
        let h = i / pairs;
        let p = i % pairs;
        let nope = head_dim - rope_dim;
        let base = h * head_dim + nope + 2usize * p;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base];
        let x1 = x[base + 1usize];
        x[base] = x0 * c - x1 * s;
        x[base + 1usize] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
pub fn kv_store(
    k: &[f32],
    v: &[f32],
    kcache: &mut [f32],
    vcache: &mut [f32],
    pos: usize,
    n_kv: usize,
    head_dim: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let total = n_kv * head_dim;
    if i < total {
        let off = (pos * n_kv * head_dim) + i;
        kcache[off] = k[i];
        vcache[off] = v[i];
    }
}

/// QK^T for one (head, position): a 64-lane plane dots the head over
/// `head_dim`; previously one thread walked `head_dim` per pair. Position is
/// `CUBE_POS_X` and head is `CUBE_POS_Y` so that a long context stays inside
/// wgpu's 65535-cube-per-dimension limit (a flat `n_heads * seq_len` axis
/// fails at ~4k tokens on 16 heads).
#[cube(launch)]
pub fn attn_scores(
    q: &[f32],
    kcache: &[f32],
    scores: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads && t < seq_len {
        // Positions before `t0` are outside a sliding window. The whole cube
        // shares `t`, so skipping the dot does not diverge the wavefront.
        if t >= t0 {
            let kh = h / (n_heads / n_kv);
            let qbase = h * head_dim;
            let kbase = t * n_kv * head_dim + kh * head_dim;
            let mut acc = 0.0f32;
            let mut d = lane;
            while d < head_dim {
                acc += q[qbase + d] * kcache[kbase + d];
                d += 64usize;
            }
            let s = plane_sum(acc);
            if lane == 0usize {
                scores[h * ctx + t] = s * scale;
            }
        }
    }
}

/// Softmax over the first `seq_len` scores of each head (one thread per
/// head; the vector is small enough that this is not a hot spot).
#[cube(launch)]
pub fn attn_softmax(scores: &mut [f32], n_heads: usize, seq_len: usize, ctx: usize, t0: usize) {
    let h = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * ctx;
        let mut mx = scores[base + t0];
        for t in (t0 + 1usize)..seq_len {
            let v = scores[base + t];
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for t in t0..seq_len {
            let e = (scores[base + t] - mx).exp();
            scores[base + t] = e;
            sum += e;
        }
        let inv = 1.0f32 / sum;
        for t in t0..seq_len {
            scores[base + t] *= inv;
        }
    }
}

#[cube(launch)]
pub fn attn_output(
    scores: &[f32],
    vcache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let total = n_heads * head_dim;
    if i < total {
        let h = i / head_dim;
        let d = i % head_dim;
        let kh = h / (n_heads / n_kv);
        let mut acc = 0.0f32;
        for t in t0..seq_len {
            acc += scores[h * ctx + t] * vcache[t * n_kv * head_dim + kh * head_dim + d];
        }
        out[i] = acc;
    }
}

/// Paged attention scores: like [`attn_scores`], but the key row for position
/// `t` comes through the block table (`table[t / block_tokens]` is the
/// physical slot; slot `s` holds tokens `[s*B, (s+1)*B)`). PagedAttention,
/// Kwon et al., arXiv:2309.06180.
#[cube(launch)]
pub fn attn_scores_paged(
    q: &[f32],
    kcache: &[f32],
    scores: &mut [f32],
    table: &[u32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
    block_tokens: usize,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads && t < seq_len && t >= t0 {
        let kh = h / (n_heads / n_kv);
        let slot = table[t / block_tokens] as usize;
        let off = t % block_tokens;
        let kbase = (slot * block_tokens + off) * n_kv * head_dim + kh * head_dim;
        let mut acc = 0.0f32;
        let mut d = lane;
        while d < head_dim {
            acc += q[h * head_dim + d] * kcache[kbase + d];
            d += 64usize;
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            scores[h * ctx + t] = s * scale;
        }
    }
}

/// Paged attention output: `scores * vcache` addressed through the block
/// table, matching [`attn_scores_paged`].
#[cube(launch)]
pub fn attn_output_paged(
    scores: &[f32],
    vcache: &[f32],
    out: &mut [f32],
    table: &[u32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
    block_tokens: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let total = n_heads * head_dim;
    if i < total {
        let h = i / head_dim;
        let d = i % head_dim;
        let kh = h / (n_heads / n_kv);
        let mut acc = 0.0f32;
        let mut t = t0;
        while t < seq_len {
            let slot = table[t / block_tokens] as usize;
            let off = t % block_tokens;
            let vbase = (slot * block_tokens + off) * n_kv * head_dim + kh * head_dim + d;
            acc += scores[h * ctx + t] * vcache[vbase];
            t += 1usize;
        }
        out[i] = acc;
    }
}

#[cube(launch)]
pub fn attn_gate(attn: &[f32], qfull: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let total = n_heads * head_dim;
    if i < total {
        let h = i / head_dim;
        let d = i % head_dim;
        let g = qfull[h * 2usize * head_dim + head_dim + d];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

#[cube(launch)]
pub fn conv1d_silu(
    qkv: &[f32],
    ring: &mut [f32],
    wconv: &[f32],
    qout: &mut [f32],
    kout: &mut [f32],
    vout: &mut [f32],
    pos: usize,
    channels: usize,
    key_dim: usize,
) {
    let c = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if c < channels {
        let mut sum = 0.0f32;
        for k in 0..4usize {
            let w = wconv[c * 4usize + k];
            if k == 3usize {
                sum += w * qkv[c];
            } else if pos >= 3usize - k {
                let slot = (pos - (3usize - k)) & 3usize;
                sum += w * ring[slot * channels + c];
            }
        }
        ring[(pos & 3usize) * channels + c] = qkv[c];
        let v = sum / (1.0f32 + (-sum).exp());
        if c < key_dim {
            qout[c] = v;
        } else if c < key_dim * 2usize {
            kout[c - key_dim] = v;
        } else {
            vout[c - key_dim * 2usize] = v;
        }
    }
}

#[cube(launch)]
pub fn gdn_gates(
    beta_in: &[f32],
    alpha_in: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    decay: &mut [f32],
    beta: &mut [f32],
    n_heads: usize,
) {
    let h = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if h < n_heads {
        let b = beta_in[h];
        beta[h] = 1.0f32 / (1.0f32 + (-b).exp());
        let x = alpha_in[h] + dt_bias[h];
        let sp = if x > 0.0f32 {
            x + (1.0f32 + (-x).exp()).ln()
        } else {
            (1.0f32 + x.exp()).ln()
        };
        let g = sp * a[h];
        decay[h] = g.exp();
    }
}

#[cube(launch)]
pub fn gdn_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    decay: &[f32],
    beta: &[f32],
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    let total = n_v_heads * head_dim;
    if i < total {
        let hv = i / head_dim;
        let hd = i % head_dim;
        // A value head reads the key head it is paired with. qwen35 and this
        // T-Qwen4 file both pair 32 with 16, which is a property of the file,
        // not of the rule.
        let qh = hv % n_k_heads;
        let d = decay[hv];
        let b = beta[hv];
        let sbase = hv * head_dim * head_dim;
        let mut kv_mem = 0.0f32;
        for kk in 0..head_dim {
            let s = state[sbase + kk * head_dim + hd] * d;
            kv_mem += s * k[qh * head_dim + kk];
        }
        let delta = (v[i] - kv_mem) * b;
        let mut acc = 0.0f32;
        for kk in 0..head_dim {
            let idx = sbase + kk * head_dim + hd;
            let s_new = state[idx] * d + k[qh * head_dim + kk] * delta;
            state[idx] = s_new;
            acc += s_new * q[qh * head_dim + kk];
        }
        out[i] = acc;
    }
}

/// Fused gated RMS norm over `n_heads` heads of `dim` values: one 64-lane
/// plane per head computes the inverse RMS and applies the weight and gate in
/// the same launch (was two kernels with an intermediate `inv` buffer).
#[cube(launch)]
pub fn gdn_norm_fused(
    y: &[f32],
    weight: &[f32],
    z: &[f32],
    out: &mut [f32],
    n_heads: usize,
    dim: usize,
    eps: f32,
    gate_sigmoid: u32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = y[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            let g = z[base + i];
            let e = 1.0f32 + (-g).exp();
            // qwen35 multiplies by SiLU. qwen4exp multiplies by a sigmoid, and
            // the two are not a rescale of each other.
            let gate = if gate_sigmoid == 0u32 {
                g / e
            } else {
                1.0f32 / e
            };
            out[base + i] = y[base + i] * inv * weight[i] * gate;
            i += 64usize;
        }
    }
}

/// Token-serial Gated DeltaNet for one chunk. Prefill uses the chunked solve
/// in `gdn`; this kernel remains as the reference that solve is checked
/// against. One workgroup owns one value head and walks the chunk; the conv
/// ring for that head lives in shared memory and is written back at the end.
/// Two value heads share a key head, so only the lower one writes the Q and K
/// ring slots.
#[cube(launch)]
fn gdn_chunk(
    qkv: &[f32],
    z: &[f32],
    beta_in: &[f32],
    alpha_in: &[f32],
    ring: &mut [f32],
    wconv: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    state: &mut [f32],
    norm_w: &[f32],
    out: &mut [f32],
    start: usize,
    count: usize,
    channels: usize,
    key_dim: usize,
    n_v_heads: usize,
    eps: f32,
    qscale: f32,
    gate_sigmoid: u32,
) {
    let hv = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let dim = 128usize;
    let qh = hv % 16usize;
    let mut rq = Shared::<[f32]>::new_slice(512usize);
    let mut rk = Shared::<[f32]>::new_slice(512usize);
    let mut rv = Shared::<[f32]>::new_slice(512usize);
    let mut qv = Shared::<[f32]>::new_slice(128usize);
    let mut kv = Shared::<[f32]>::new_slice(128usize);
    let mut vv = Shared::<[f32]>::new_slice(128usize);
    let mut yv = Shared::<[f32]>::new_slice(128usize);
    let mut sc = Shared::<[f32]>::new_slice(8usize);

    if hv < n_v_heads && d < dim {
        for slot in 0..4usize {
            let base = slot * channels;
            rq[slot * dim + d] = ring[base + qh * dim + d];
            rk[slot * dim + d] = ring[base + key_dim + qh * dim + d];
            rv[slot * dim + d] = ring[base + key_dim * 2usize + hv * dim + d];
        }
        sync_cube();

        for t in 0..count {
            let pos = start + t;
            let src = t * channels;
            let cq = qkv[src + qh * dim + d];
            let ck = qkv[src + key_dim + qh * dim + d];
            let cv = qkv[src + key_dim * 2usize + hv * dim + d];
            let qc = qh * dim + d;
            let kc = key_dim + qh * dim + d;
            let vc = key_dim * 2usize + hv * dim + d;

            let mut sq = 0.0f32;
            let mut sk = 0.0f32;
            let mut sv = 0.0f32;
            for k in 0..4usize {
                let wq = wconv[qc * 4usize + k];
                let wk = wconv[kc * 4usize + k];
                let wv = wconv[vc * 4usize + k];
                if k == 3usize {
                    sq += wq * cq;
                    sk += wk * ck;
                    sv += wv * cv;
                } else if pos >= 3usize - k {
                    let slot = (pos - (3usize - k)) & 3usize;
                    sq += wq * rq[slot * dim + d];
                    sk += wk * rk[slot * dim + d];
                    sv += wv * rv[slot * dim + d];
                }
            }
            let slot_now = pos & 3usize;
            rq[slot_now * dim + d] = cq;
            rk[slot_now * dim + d] = ck;
            rv[slot_now * dim + d] = cv;
            qv[d] = sq / (1.0f32 + (-sq).exp());
            kv[d] = sk / (1.0f32 + (-sk).exp());
            vv[d] = sv / (1.0f32 + (-sv).exp());
            sync_cube();

            if d == 0usize {
                let mut sumq = 0.0f32;
                let mut sumk = 0.0f32;
                for i in 0..dim {
                    let qq = qv[i];
                    let kk = kv[i];
                    sumq += qq * qq;
                    sumk += kk * kk;
                }
                sc[0] = qscale / f32::sqrt(sumq + eps);
                sc[1] = 1.0f32 / f32::sqrt(sumk + eps);
                let b = beta_in[t * n_v_heads + hv];
                sc[3] = 1.0f32 / (1.0f32 + (-b).exp());
                let x = alpha_in[t * n_v_heads + hv] + dt_bias[hv];
                let sp = if x > 0.0f32 {
                    x + (1.0f32 + (-x).exp()).ln()
                } else {
                    (1.0f32 + x.exp()).ln()
                };
                sc[2] = (sp * a[hv]).exp();
            }
            sync_cube();
            qv[d] *= sc[0];
            kv[d] *= sc[1];
            let decay = sc[2];
            let beta = sc[3];
            sync_cube();

            let sbase = hv * dim * dim;
            let mut kv_mem = 0.0f32;
            // Stride-4 so four state loads stay in flight. The K axis is not
            // contiguous per lane (adjacent lanes own adjacent columns), so this
            // is the widest vector the layout allows without a transpose.
            for kk in 0..32usize {
                let b = kk * 4usize;
                let s0 = state[sbase + b * dim + d];
                let s1 = state[sbase + (b + 1usize) * dim + d];
                let s2 = state[sbase + (b + 2usize) * dim + d];
                let s3 = state[sbase + (b + 3usize) * dim + d];
                kv_mem += s0 * decay * kv[b];
                kv_mem += s1 * decay * kv[b + 1usize];
                kv_mem += s2 * decay * kv[b + 2usize];
                kv_mem += s3 * decay * kv[b + 3usize];
            }
            let delta = (vv[d] - kv_mem) * beta;
            let mut acc = 0.0f32;
            for kk in 0..32usize {
                let b = kk * 4usize;
                let i0 = sbase + b * dim + d;
                let i1 = sbase + (b + 1usize) * dim + d;
                let i2 = sbase + (b + 2usize) * dim + d;
                let i3 = sbase + (b + 3usize) * dim + d;
                let n0 = state[i0] * decay + kv[b] * delta;
                let n1 = state[i1] * decay + kv[b + 1usize] * delta;
                let n2 = state[i2] * decay + kv[b + 2usize] * delta;
                let n3 = state[i3] * decay + kv[b + 3usize] * delta;
                state[i0] = n0;
                state[i1] = n1;
                state[i2] = n2;
                state[i3] = n3;
                acc += n0 * qv[b] + n1 * qv[b + 1usize] + n2 * qv[b + 2usize] + n3 * qv[b + 3usize];
            }
            yv[d] = acc;
            sync_cube();

            if d == 0usize {
                let mut sum = 0.0f32;
                for i in 0..dim {
                    let v = yv[i];
                    sum += v * v;
                }
                sc[4] = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
            }
            sync_cube();
            let zi = z[t * n_v_heads * dim + hv * dim + d];
            let e = 1.0f32 + (-zi).exp();
            let gate = if gate_sigmoid == 0u32 {
                zi / e
            } else {
                1.0f32 / e
            };
            out[t * n_v_heads * dim + hv * dim + d] = yv[d] * sc[4] * norm_w[d] * gate;
            sync_cube();
        }

        for slot in 0..4usize {
            let base = slot * channels;
            if hv < 16usize {
                ring[base + qh * dim + d] = rq[slot * dim + d];
                ring[base + key_dim + qh * dim + d] = rk[slot * dim + d];
            }
            ring[base + key_dim * 2usize + hv * dim + d] = rv[slot * dim + d];
        }
    }
}

/// Q8-quantize an activation vector: one thread per 32-element block, int8
/// values sign-extended into `i32` (so the matvec reads them without
/// unpacking) and one f32 scale per block. The scale maps the block's largest
/// magnitude to 127.
#[cube(launch)]
pub fn quantize_q8(x: &[f32], y: &mut [i32], ys: &mut [f32], n: usize) {
    let b = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if b < n / 32usize {
        let base = b * 32usize;
        let mut amax = 0.0f32;
        for i in 0..32usize {
            let v = f32::abs(x[base + i]);
            if v > amax {
                amax = v;
            }
        }
        let d = amax / 127.0f32;
        let inv = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
        for i in 0..32usize {
            let v = x[base + i] * inv;
            let r = if v >= 0.0f32 { v + 0.5f32 } else { v - 0.5f32 };
            y[base + i] = i32::cast_from(r);
        }
        ys[b] = d;
    }
}

/// Inverse of [`quantize_q8`]: `out[i] = y[i] * ys[i / 32]`. The prefill tile
/// dots f32, and decode's matvec dots these same rounded codes, so the tile
/// has to see the rounded values rather than the original activation.
#[cube(launch)]
pub fn dequant_q8(y: &[i32], ys: &[f32], out: &mut [f32], n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        out[i] = f32::cast_from(y[i]) * ys[i / 32usize];
    }
}

/// Gather the head's two stored half-logit vectors into vocabulary order and
/// multiply by each stored row's companion scale: `out[v] =
/// dot[perm[v]] * scale[perm[v]]`, with `dot = [lo | hi]`. Lets the argmax
/// run on the device without reading vocabulary-sized logits back.
#[cube(launch)]
pub fn head_gather_scale(
    lo: &[f32],
    hi: &[f32],
    perm: &[u32],
    scale: &[f32],
    out: &mut [f32],
    lo_rows: usize,
    n_vocab: usize,
) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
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
pub fn argmax1(logits: &[f32], vals: &mut [f32], idxs: &mut [u32], n: usize, chunks: usize) {
    let c = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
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
pub fn argmax2(vals: &[f32], idxs: &[u32], tok_out: &mut [u32], chunks: usize) {
    let c = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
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
pub fn set_id(ids: &mut [u32], pos: usize, val: u32) {
    if UNIT_POS_X == 0u32 {
        ids[pos] = val;
    }
}

#[cube(launch)]
pub fn copy_f32(src: &[f32], dst: &mut [f32], src_off: usize, dst_off: usize, n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        dst[dst_off + i] = src[src_off + i];
    }
}

#[cube(launch)]
pub fn zero_fill(buf: &mut [f32], n: usize) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS_X as usize;
    if i < n {
        buf[i] = 0.0f32;
    }
}

/// P5_1, U27_1, T3_2 and U81_1. `kind` picks the slice dot; the block geometry
/// is `elems` and `block_bytes`, the same split as the Q2 kernels.
#[cube(launch)]
pub fn matvec_ternary(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    elems: usize,
    block_bytes: usize,
    kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let x = b * elems + si * 32usize;
            let s = b * slices + si;
            acc0 += ternary_slice(w, base0 + b * block_bytes, si, y, x, kind) * ys[s];
            acc1 += ternary_slice(w, base1 + b * block_bytes, si, y, x, kind) * ys[s];
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

/// Elastic (EQ1/EQ2/EQ3/EQ4/EQ6/EQ8) routed-expert matvec. One decoded block
/// drives 256 weights; `tab` is the 2 KiB SignSwap base table. `scale_base1`
/// is 0 for unscaled weights, else `offset + 1` into the companion row-scale
/// table so the output row is multiplied by its effective row scale.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matvec_eq(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    elems: usize,
    block_bytes: usize,
    kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let x = b * elems + si * 32usize;
            let s = b * slices + si;
            acc0 += eq_slice_dot(w, tab, base0 + b * block_bytes, si, y, x, kind) * ys[s];
            acc1 += eq_slice_dot(w, tab, base1 + b * block_bytes, si, y, x, kind) * ys[s];
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        let m0 = eq_row_scale(scale, scale_base1, row);
        let m1 = eq_row_scale(scale, scale_base1, row2);
        if lane == 0usize {
            out[row] = s0 * m0;
            out[row2] = s1 * m1;
        }
    }
}

#[cube]
fn eq_row_scale(scale: &[f32], scale_base1: usize, row: usize) -> f32 {
    if scale_base1 == 0usize {
        1.0f32
    } else {
        scale[scale_base1 - 1usize + row]
    }
}

/// Elastic batched matmul over `m` Q8 activation rows: 4-token tile, two
/// output rows per lane pair, each decoded weight reused across all four
/// tokens via `eq_slice_dot4`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matmul_eq(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    elems: usize,
    block_bytes: usize,
    kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < m {
        let row2 = clamp_row(row + 1usize, out_dim);
        let last = m - 1usize;
        let t1 = if t0 + 1usize <= last {
            t0 + 1usize
        } else {
            last
        };
        let t2 = if t0 + 2usize <= last {
            t0 + 2usize
        } else {
            last
        };
        let t3 = if t0 + 3usize <= last {
            t0 + 3usize
        } else {
            last
        };
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let x = b * elems + si * 32usize;
            let (q0, q1, q2, q3) = eq_slice_dot4(
                w,
                tab,
                base0 + b * block_bytes,
                si,
                y,
                ys,
                t0 * in_dim + x,
                t1 * in_dim + x,
                t2 * in_dim + x,
                t3 * in_dim + x,
                kind,
            );
            a0 += q0;
            a1 += q1;
            a2 += q2;
            a3 += q3;
            let (u0, u1, u2, u3) = eq_slice_dot4(
                w,
                tab,
                base1 + b * block_bytes,
                si,
                y,
                ys,
                t0 * in_dim + x,
                t1 * in_dim + x,
                t2 * in_dim + x,
                t3 * in_dim + x,
                kind,
            );
            c0 += u0;
            c1 += u1;
            c2 += u2;
            c3 += u3;
            wi += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(c0);
        let v1 = plane_sum(c1);
        let v2 = plane_sum(c2);
        let v3 = plane_sum(c3);
        let m0 = eq_row_scale(scale, scale_base1, row);
        let m1 = eq_row_scale(scale, scale_base1, row2);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0 * m0;
            out[t0 * out_dim + row2] = v0 * m1;
            if t0 + 1usize < m {
                out[t1 * out_dim + row] = s1 * m0;
                out[t1 * out_dim + row2] = v1 * m1;
            }
            if t0 + 2usize < m {
                out[t2 * out_dim + row] = s2 * m0;
                out[t2 * out_dim + row2] = v2 * m1;
            }
            if t0 + 3usize < m {
                out[t3 * out_dim + row] = s3 * m0;
                out[t3 * out_dim + row2] = v3 * m1;
            }
        }
    }
}

/// Elastic matmul for one routed expert over its pair list, the grouped
/// counterpart of [`matmul_eq`] with pair indirection and a row-scale table
/// offset.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn matmul_eq_grouped(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    pairs: &[u32],
    out: &mut [f32],
    w_base: usize,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    elems: usize,
    block_bytes: usize,
    kind: u32,
    by_pair: u32,
    n_used: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let t0 = (CUBE_POS_Z as usize) * TOKENS_PER_TILE;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim && t0 < n_tokens {
        let row2 = clamp_row(row + 1usize, out_dim);
        let last = pair_start + n_tokens - 1usize;
        let p0 = usize::cast_from(pairs[pair_start + t0]);
        let p1 = usize::cast_from(
            pairs[if pair_start + t0 + 1usize <= last {
                pair_start + t0 + 1usize
            } else {
                last
            }],
        );
        let p2 = usize::cast_from(
            pairs[if pair_start + t0 + 2usize <= last {
                pair_start + t0 + 2usize
            } else {
                last
            }],
        );
        let p3 = usize::cast_from(
            pairs[if pair_start + t0 + 3usize <= last {
                pair_start + t0 + 3usize
            } else {
                last
            }],
        );
        let (r0, r1, r2, r3) = if by_pair == 0u32 {
            (p0 / n_used, p1 / n_used, p2 / n_used, p3 / n_used)
        } else {
            (p0, p1, p2, p3)
        };
        let slices = elems / 32usize;
        let nb = in_dim / elems;
        let base0 = w_base + row * nb * block_bytes;
        let base1 = w_base + row2 * nb * block_bytes;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut c0 = 0.0f32;
        let mut c1 = 0.0f32;
        let mut c2 = 0.0f32;
        let mut c3 = 0.0f32;
        let mut wi = lane;
        while wi < nb * slices {
            let b = wi / slices;
            let si = wi % slices;
            let x = b * elems + si * 32usize;
            let (q0, q1, q2, q3) = eq_slice_dot4(
                w,
                tab,
                base0 + b * block_bytes,
                si,
                y,
                ys,
                r0 * in_dim + x,
                r1 * in_dim + x,
                r2 * in_dim + x,
                r3 * in_dim + x,
                kind,
            );
            a0 += q0;
            a1 += q1;
            a2 += q2;
            a3 += q3;
            let (u0, u1, u2, u3) = eq_slice_dot4(
                w,
                tab,
                base1 + b * block_bytes,
                si,
                y,
                ys,
                r0 * in_dim + x,
                r1 * in_dim + x,
                r2 * in_dim + x,
                r3 * in_dim + x,
                kind,
            );
            c0 += u0;
            c1 += u1;
            c2 += u2;
            c3 += u3;
            wi += 64usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(c0);
        let v1 = plane_sum(c1);
        let v2 = plane_sum(c2);
        let v3 = plane_sum(c3);
        let m0 = eq_row_scale(scale, scale_base1, row);
        let m1 = eq_row_scale(scale, scale_base1, row2);
        if lane == 0usize {
            out[p0 * out_dim + row] = s0 * m0;
            out[p0 * out_dim + row2] = v0 * m1;
            if t0 + 1usize < n_tokens {
                out[p1 * out_dim + row] = s1 * m0;
                out[p1 * out_dim + row2] = v1 * m1;
            }
            if t0 + 2usize < n_tokens {
                out[p2 * out_dim + row] = s2 * m0;
                out[p2 * out_dim + row2] = v2 * m1;
            }
            if t0 + 3usize < n_tokens {
                out[p3 * out_dim + row] = s3 * m0;
                out[p3 * out_dim + row2] = v3 * m1;
            }
        }
    }
}

#[cube]
fn iq_chunk_dot(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    xbase: usize,
    kind: u32,
    grid64: &[u32],
    grid32: &[u32],
    signs: &Shared<[u32]>,
    vals: &Shared<[f32]>,
) -> f32 {
    match kind {
        16u32 => iq2_xxs_chunk(w, base, chunk, y, ys, xbase, grid64, signs),
        17u32 => iq2_xs_chunk(w, base, chunk, y, ys, xbase, grid64, signs),
        18u32 => iq3_xxs_chunk(w, base, chunk, y, ys, xbase, grid32, signs),
        19u32 => iq1_s_chunk(w, base, chunk, y, ys, xbase, grid64),
        21u32 => iq3_s_chunk(w, base, chunk, y, ys, xbase, grid32),
        22u32 => iq2_s_chunk(w, base, chunk, y, ys, xbase, grid64),
        _ => iq4_xs_chunk(w, base, chunk, y, ys, xbase, vals),
    }
}

#[cube(launch)]
pub fn matvec_iq(
    w: &[u32],
    grid64: &[u32],
    grid32: &[u32],
    signs: &[u32],
    vals: &[f32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    kind: u32,
    block_bytes: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut svals = Shared::<[f32]>::new_slice(16usize);
    if tid < 16usize {
        svals[tid] = vals[tid];
    }
    let mut ssigns = Shared::<[u32]>::new_slice(32usize);
    if tid < 32usize {
        ssigns[tid] = signs[tid];
    }
    sync_cube();
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 256usize;
        let chunk = lane % 8usize;
        let base0 = row * nb * block_bytes;
        let base1 = row2 * nb * block_bytes;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let off0 = base0 + b * block_bytes;
            let off1 = base1 + b * block_bytes;
            let x = b * 256usize + chunk * 32usize;
            acc0 += iq_chunk_dot(
                w, off0, chunk, y, ys, x, kind, grid64, grid32, &ssigns, &svals,
            );
            acc1 += iq_chunk_dot(
                w, off1, chunk, y, ys, x, kind, grid64, grid32, &ssigns, &svals,
            );
            b += 8usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

/// Batched IQ matvec over `n_experts` arena slots: expert `e`'s weight rows
/// start at byte offset `slots[e] * slot_bytes` in `w`, and its activation at
/// element offset 0 (shared `x`, `act_stride == 0`) or `e * in_dim` (per-expert
/// activation buffer, e.g. after swiglu/q8). One launch covers all experts of
/// a routed group instead of one launch per expert.
#[cube(launch)]
pub fn matvec_iq_slots(
    w: &[u32],
    grid64: &[u32],
    grid32: &[u32],
    signs: &[u32],
    vals: &[f32],
    slots: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    kind: u32,
    block_bytes: usize,
    slot_bytes: usize,
    act_stride: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut svals = Shared::<[f32]>::new_slice(16usize);
    if tid < 16usize {
        svals[tid] = vals[tid];
    }
    let mut ssigns = Shared::<[u32]>::new_slice(32usize);
    if tid < 32usize {
        ssigns[tid] = signs[tid];
    }
    sync_cube();
    let lane = tid % 64usize;
    let row_all = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    let total = n_experts * out_dim;
    if row_all < total {
        let e = row_all / out_dim;
        let row = row_all % out_dim;
        let row2 = if row + 1usize < out_dim {
            row + 1usize
        } else {
            row
        };
        let base = (slots[e] as usize) * slot_bytes;
        let nb = in_dim / 256usize;
        let chunk = lane % 8usize;
        let base0 = base + row * nb * block_bytes;
        let base1 = base + row2 * nb * block_bytes;
        let act = if act_stride == 0usize {
            0usize
        } else {
            e * in_dim
        };
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut b = lane / 8usize;
        while b < nb {
            let x = act + b * 256usize + chunk * 32usize;
            acc0 += iq_chunk_dot(
                w,
                base0 + b * block_bytes,
                chunk,
                y,
                ys,
                x,
                kind,
                grid64,
                grid32,
                &ssigns,
                &svals,
            );
            acc1 += iq_chunk_dot(
                w,
                base1 + b * block_bytes,
                chunk,
                y,
                ys,
                x,
                kind,
                grid64,
                grid32,
                &ssigns,
                &svals,
            );
            b += 8usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[e * out_dim + row] = s0;
            out[e * out_dim + row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_iq4_nl(
    w: &[u32],
    vals: &[f32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 18usize;
        let base1 = row2 * nb * 18usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut b = lane;
        while b < nb {
            acc0 += iq4_nl_chunk(w, base0 + b * 18usize, y, ys, b * 32usize, vals);
            acc1 += iq4_nl_chunk(w, base1 + b * 18usize, y, ys, b * 32usize, vals);
            b += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube(launch)]
pub fn matvec_bf16(
    w: &[u32],
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let row = ((CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize)
        * ROWS_PER_GROUP
        + tid / 64usize)
        * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / 32usize;
        let base0 = row * nb * 16usize;
        let base1 = row2 * nb * 16usize;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut wi = lane;
        while wi < nb * 8usize {
            let b = wi / 8usize;
            let w0 = wi % 8usize;
            let v = y[b * 8usize + w0];
            let a = w[base0 + b * 16usize + w0 * 2usize];
            let bb = w[base0 + b * 16usize + w0 * 2usize + 1usize];
            let f0 = f32::reinterpret(a << 16u32);
            let f1 = f32::reinterpret(a & 0xFFFF0000u32);
            let f2 = f32::reinterpret(bb << 16u32);
            let f3 = f32::reinterpret(bb & 0xFFFF0000u32);
            let mut s0 = 0.0f32;
            s0 += f0 * f32::cast_from(v.extract(0usize));
            s0 += f1 * f32::cast_from(v.extract(1usize));
            s0 += f2 * f32::cast_from(v.extract(2usize));
            s0 += f3 * f32::cast_from(v.extract(3usize));
            acc0 += ys[b] * s0;
            let c = w[base1 + b * 16usize + w0 * 2usize];
            let d = w[base1 + b * 16usize + w0 * 2usize + 1usize];
            let g0 = f32::reinterpret(c << 16u32);
            let g1 = f32::reinterpret(c & 0xFFFF0000u32);
            let g2 = f32::reinterpret(d << 16u32);
            let g3 = f32::reinterpret(d & 0xFFFF0000u32);
            let mut s1 = 0.0f32;
            s1 += g0 * f32::cast_from(v.extract(0usize));
            s1 += g1 * f32::cast_from(v.extract(1usize));
            s1 += g2 * f32::cast_from(v.extract(2usize));
            s1 += g3 * f32::cast_from(v.extract(3usize));
            acc1 += ys[b] * s1;
            wi += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            out[row2] = s1;
        }
    }
}

#[cube]
fn ternary_slice(
    w: &[u32],
    base: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
    kind: u32,
) -> f32 {
    match kind {
        64u32 => p5_slice_dot(w, base, si, y, xbase),
        66u32 => u27_slice_dot(w, base, si, y, xbase),
        67u32 => t3_slice_dot(w, base, si, y, xbase),
        _ => u81_slice_dot(w, base, si, y, xbase),
    }
}

// ---- launch wrappers ----

/// Keep a row index inside the tensor so trailing rows redo the last one
/// instead of reading past the weights.
#[cube]
fn clamp_row(row: usize, out_dim: usize) -> usize {
    if row < out_dim { row } else { out_dim - 1usize }
}

fn grid(n: usize) -> (CubeCount, CubeDim) {
    (
        CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
        CubeDim::new_1d(256),
    )
}

pub(crate) fn arg(handle: &Handle, _len: usize) -> BufferArg {
    // cubecl 0.12's `BufferBinding::from(TensorBinding)` sets
    // `BufferExtent::Handle`, which derives the kernel-visible length from the
    // handle's byte size and the kernel's element size. One `arg()` therefore
    // works for f32, u32, Vector<u32,4> and Vector<i32,4> bindings alike; every
    // kernel here bounds its reads by runtime arguments, not by slice length.
    BufferArg::Handle {
        handle: cubecl::frontend::BufferBinding::from(cubecl::frontend::TensorBinding {
            handle: handle.clone().binding(),
            strides: cubecl_zspace::Strides::new(&[1]),
            shape: cubecl_zspace::Shape::new([1]),
            tiling: cubecl_zspace::Tiling::UNTILED,
        }),
    }
}

struct IqTableSet {
    grid64: Handle,
    grid32: Handle,
    signs: Handle,
    vals: Handle,
}

fn upload_words(client: &Client, words: &[u32]) -> Handle {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn grid64_words(grid: &[u64]) -> Vec<u32> {
    let mut out = Vec::with_capacity(grid.len() * 2);
    for &v in grid {
        out.push(v as u32);
        out.push((v >> 32) as u32);
    }
    out
}

fn bytes_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        })
        .collect()
}

/// The 2 KiB SignSwap base table, uploaded once per client. Re-uploading it
/// on every EQ expert matvec added a small transfer to each launch in the
/// busiest loop.
pub(crate) fn eq_tab(client: &Client) -> Handle {
    static CACHE: OnceLock<Mutex<HashMap<ServiceId, Handle>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = client.service_id();
    if let Some(h) = cache.lock().unwrap().get(&key) {
        return h.clone();
    }
    let base_bytes: Vec<u8> = hoshino_num::EQ_BASE.iter().map(|&v| v as u8).collect();
    let h = client.create_from_slice(&base_bytes);
    cache.lock().unwrap().insert(key, h.clone());
    h
}

fn eq_unit_scale(client: &Client) -> Handle {
    static CACHE: OnceLock<Mutex<HashMap<ServiceId, Handle>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = client.service_id();
    if let Some(h) = cache.lock().unwrap().get(&key) {
        return h.clone();
    }
    let h = client.create_from_slice(&1.0f32.to_le_bytes());
    cache.lock().unwrap().insert(key, h.clone());
    h
}

fn iq_tables(client: &Client, kind: u32) -> IqTableSet {
    static CACHE: OnceLock<Mutex<HashMap<(ServiceId, u32), IqTableSet>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (client.service_id(), kind);
    if let Some(t) = cache.lock().unwrap().get(&key) {
        return IqTableSet {
            grid64: t.grid64.clone(),
            grid32: t.grid32.clone(),
            signs: t.signs.clone(),
            vals: t.vals.clone(),
        };
    }
    let vals_f: Vec<f32> = VALUES.iter().map(|&v| v as f32).collect();
    let mut vals_bytes = Vec::with_capacity(vals_f.len() * 4);
    for &v in &vals_f {
        vals_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let vals = client.create_from_slice(&vals_bytes);
    let signs = upload_words(client, &bytes_words(&ksigns_iq2xs));
    let (grid64, grid32) = match kind {
        16 => {
            let g = upload_words(client, &grid64_words(&iq2xxs_grid));
            (g.clone(), g)
        }
        17 => {
            let g = upload_words(client, &grid64_words(&iq2xs_grid));
            (g.clone(), g)
        }
        18 => {
            let g = upload_words(client, &iq3xxs_grid);
            (g.clone(), g)
        }
        19 => {
            let g = upload_words(client, &grid64_words(&iq1s_grid));
            (g.clone(), g)
        }
        21 => {
            let g = upload_words(client, &iq3s_grid);
            (g.clone(), g)
        }
        22 => {
            let g = upload_words(client, &grid64_words(&iq2s_grid));
            (g.clone(), g)
        }
        _ => (signs.clone(), signs.clone()),
    };
    let t = IqTableSet {
        grid64: grid64.clone(),
        grid32: grid32.clone(),
        signs: signs.clone(),
        vals: vals.clone(),
    };
    cache.lock().unwrap().insert(key, t);
    IqTableSet {
        grid64,
        grid32,
        signs,
        vals,
    }
}

fn launch_matvec(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
) {
    // A dispatch dimension is capped at 65535 workgroups and a 64-lane group
    // is one GCN wavefront, so one workgroup carries ROWS_PER_GROUP rows and
    // rows past the dispatch cap spill onto the grid's y axis.
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    // Weight buffers are padded one word past the tensor end (see the
    // `hoshino_num` word loaders), so the length is the byte length rounded up.
    let words = out_dim * fmt.row_words(in_dim);
    let vectors = out_dim * fmt.row_vectors(in_dim);

    match fmt {
        QuantFormat::F32 => {
            // One plane writes one row. The quantized kernels pack two,
            // so their grid is half of this one.
            let groups = out_dim.div_ceil(ROWS_PER_GROUP);
            let gx = groups.min(65535);
            let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
            matvec_f32::launch(
                client,
                count,
                dim,
                arg(w, out_dim * in_dim),
                arg(y, in_dim),
                arg(out, out_dim),
                out_dim,
                in_dim,
            )
        }
        QuantFormat::Q4_0 => matvec_q4_0::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q2_0 | QuantFormat::PQ2_0 => matvec_q2bits::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
            fmt.block_elems,
            fmt.block_bytes,
        ),
        QuantFormat::Q8_0 => matvec_q8_0::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q4_K => matvec_q4k::launch(
            client,
            count,
            dim,
            arg(w, vectors),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q5_K => matvec_q5k::launch(
            client,
            count,
            dim,
            arg(w, vectors),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q6_K => matvec_q6k::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::P5_1 | QuantFormat::U27_1 | QuantFormat::T3_2 | QuantFormat::U81_1 => {
            matvec_ternary::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(y, in_dim),
                arg(ys, in_dim / 32),
                arg(out, out_dim),
                out_dim,
                in_dim,
                fmt.block_elems,
                fmt.block_bytes,
                fmt.kind,
            )
        }
        QuantFormat::EQ1
        | QuantFormat::EQ2
        | QuantFormat::EQ3
        | QuantFormat::EQ4
        | QuantFormat::EQ6
        | QuantFormat::EQ8 => {
            let tab = eq_tab(client);
            let unit = eq_unit_scale(client);
            matvec_eq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&tab, 512),
                arg(&unit, 1),
                0usize,
                arg(y, in_dim),
                arg(ys, in_dim / 32),
                arg(out, out_dim),
                out_dim,
                in_dim,
                fmt.block_elems,
                fmt.block_bytes,
                fmt.kind,
            )
        }
        QuantFormat::BF16 => matvec_bf16::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::IQ4_NL => {
            let t = iq_tables(client, fmt.kind);
            matvec_iq4_nl::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&t.vals, 16),
                arg(y, in_dim),
                arg(ys, in_dim / 32),
                arg(out, out_dim),
                out_dim,
                in_dim,
            )
        }
        QuantFormat::IQ2_XXS
        | QuantFormat::IQ2_XS
        | QuantFormat::IQ2_S
        | QuantFormat::IQ3_XXS
        | QuantFormat::IQ3_S
        | QuantFormat::IQ1_S
        | QuantFormat::IQ4_XS => {
            let t = iq_tables(client, fmt.kind);
            matvec_iq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&t.grid64, 1),
                arg(&t.grid32, 1),
                arg(&t.signs, 32),
                arg(&t.vals, 16),
                arg(y, in_dim),
                arg(ys, in_dim / 32),
                arg(out, out_dim),
                out_dim,
                in_dim,
                fmt.kind,
                fmt.block_bytes,
            )
        }
        other => panic!("unsupported weight format {}", other.name),
    }
}

fn launch_matmul_q4k(
    client: &Client,
    w: &Handle,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = m.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    let vectors = out_dim * QuantFormat::Q4_K.row_vectors(in_dim);

    matmul_q4k::launch(
        client,
        count,
        dim,
        arg(w, vectors),
        arg(y, in_dim * m),
        arg(ys, in_dim / 32 * m),
        arg(out, out_dim * m),
        out_dim,
        in_dim,
        m,
    );
}

fn launch_matmul(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = m.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    let words = out_dim * fmt.row_words(in_dim);
    let vectors = out_dim * fmt.row_vectors(in_dim);

    match fmt {
        QuantFormat::Q4_K => matmul_q4k::launch(
            client,
            count,
            dim,
            arg(w, vectors),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::Q5_K => matmul_q5k::launch(
            client,
            count,
            dim,
            arg(w, vectors),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::Q6_K => matmul_q6k::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::Q8_0 => matmul_q8_0::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::Q4_0 => matmul_q4_0::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::Q2_0 | QuantFormat::PQ2_0 => matmul_q2bits::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
            fmt.block_elems,
            fmt.block_bytes,
        ),
        QuantFormat::BF16 => matmul_bf16::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim * m),
            arg(ys, in_dim / 32 * m),
            arg(out, out_dim * m),
            out_dim,
            in_dim,
            m,
        ),
        QuantFormat::IQ2_XXS
        | QuantFormat::IQ2_XS
        | QuantFormat::IQ2_S
        | QuantFormat::IQ3_XXS
        | QuantFormat::IQ3_S
        | QuantFormat::IQ1_S
        | QuantFormat::IQ4_XS => {
            let t = iq_tables(client, fmt.kind);
            matmul_iq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&t.grid64, 1),
                arg(&t.grid32, 1),
                arg(&t.signs, 32),
                arg(&t.vals, 16),
                arg(y, in_dim * m),
                arg(ys, in_dim / 32 * m),
                arg(out, out_dim * m),
                out_dim,
                in_dim,
                m,
                fmt.kind,
                fmt.block_bytes,
            )
        }
        QuantFormat::EQ1
        | QuantFormat::EQ2
        | QuantFormat::EQ3
        | QuantFormat::EQ4
        | QuantFormat::EQ6
        | QuantFormat::EQ8 => {
            let tab = eq_tab(client);
            let unit = eq_unit_scale(client);
            matmul_eq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&tab, 512),
                arg(&unit, 1),
                0usize,
                arg(y, in_dim * m),
                arg(ys, in_dim / 32 * m),
                arg(out, out_dim * m),
                out_dim,
                in_dim,
                m,
                fmt.block_elems,
                fmt.block_bytes,
                fmt.kind,
            )
        }
        // F32 weights take f32 activations (`matmul_f32`), not a Q8 y.
        QuantFormat::F32 => {
            let _ = (client, w, y, ys, out, out_dim, in_dim, m);
            panic!("F32 prefill uses matmul_f32, not the Q8 matmul dispatch");
        }
        _ => {
            let _ = (client, w, y, ys, out, out_dim, in_dim, m);
            panic!("batched matmul not implemented for this format");
        }
    };
}

/// Batched F32 matmul (router, shared-expert scalar): f32 weights, f32
/// activations, 4-token tile.
pub fn launch_matmul_f32(
    client: &Client,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = m.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    matmul_f32::launch(
        client,
        count,
        dim,
        arg(w, out_dim * in_dim),
        arg(x, in_dim * m),
        arg(out, out_dim * m),
        out_dim,
        in_dim,
        m,
    );
}

/// One grouped expert matmul (IQ codecs): one expert's pairs in `pairs`, the
/// expert's weight at word `w_base` of the layer staging buffer.
pub fn launch_matmul_iq_grouped(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    w_words: usize,
    y: &Handle,
    ys: &Handle,
    pairs: &Handle,
    pairs_len: usize,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) {
    let t = iq_tables(client, fmt.kind);
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = n_tokens.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles.max(1));
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    matmul_iq_grouped::launch(
        client,
        count,
        dim,
        arg(w, w_words),
        arg(&t.grid64, 1),
        arg(&t.grid32, 1),
        arg(&t.signs, 32),
        arg(&t.vals, 16),
        arg(y, in_dim * m_pairs),
        arg(ys, in_dim / 32 * m_pairs),
        arg(pairs, pairs_len),
        arg(out, out_dim * m_pairs),
        w_base,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        fmt.kind,
        fmt.block_bytes,
        by_pair,
        n_used,
    );
}

/// Quantized matvec with the companion row-scale table for Elastic formats.
/// `scale_base1` is 0 for unscaled, else `row_offset + 1` into `scale`.
#[allow(clippy::too_many_arguments)]
fn launch_matvec_scaled(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    scale: &Handle,
    scale_len: usize,
    scale_base1: usize,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
) {
    match fmt {
        QuantFormat::EQ1
        | QuantFormat::EQ2
        | QuantFormat::EQ3
        | QuantFormat::EQ4
        | QuantFormat::EQ6
        | QuantFormat::EQ8 => {
            let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
            let gx = groups.min(65535);
            let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
            let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
            let words = out_dim * fmt.row_words(in_dim);
            let tab = eq_tab(client);
            matvec_eq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&tab, 512),
                arg(scale, scale_len),
                scale_base1,
                arg(y, in_dim),
                arg(ys, in_dim / 32),
                arg(out, out_dim),
                out_dim,
                in_dim,
                fmt.block_elems,
                fmt.block_bytes,
                fmt.kind,
            )
        }
        _ => launch_matvec(client, fmt, w, y, ys, out, out_dim, in_dim),
    }
}

/// Batched matmul with the companion row-scale table for Elastic formats.
#[allow(clippy::too_many_arguments)]
fn launch_matmul_scaled(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    scale: &Handle,
    scale_len: usize,
    scale_base1: usize,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    match fmt {
        QuantFormat::EQ1
        | QuantFormat::EQ2
        | QuantFormat::EQ3
        | QuantFormat::EQ4
        | QuantFormat::EQ6
        | QuantFormat::EQ8 => {
            let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
            let gx = groups.min(65535);
            let tiles = m.div_ceil(TOKENS_PER_TILE) as u32;
            let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles);
            let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
            let words = out_dim * fmt.row_words(in_dim);
            let tab = eq_tab(client);
            matmul_eq::launch(
                client,
                count,
                dim,
                arg(w, words),
                arg(&tab, 512),
                arg(scale, scale_len),
                scale_base1,
                arg(y, in_dim * m),
                arg(ys, in_dim / 32 * m),
                arg(out, out_dim * m),
                out_dim,
                in_dim,
                m,
                fmt.block_elems,
                fmt.block_bytes,
                fmt.kind,
            )
        }
        _ => launch_matmul(client, fmt, w, y, ys, out, out_dim, in_dim, m),
    }
}

/// One grouped Elastic expert matmul: one expert's pairs in `pairs`, weights
/// at byte `w_base` of the staging buffer, row scales at `scale_base1`.
#[allow(clippy::too_many_arguments)]
pub fn launch_matmul_eq_grouped(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    w_words: usize,
    scale: &Handle,
    scale_len: usize,
    scale_base1: usize,
    y: &Handle,
    ys: &Handle,
    pairs: &Handle,
    pairs_len: usize,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) {
    let tab = eq_tab(client);
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = n_tokens.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles.max(1));
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    matmul_eq_grouped::launch(
        client,
        count,
        dim,
        arg(w, w_words),
        arg(&tab, 512),
        arg(scale, scale_len),
        scale_base1,
        arg(y, in_dim * m_pairs),
        arg(ys, in_dim / 32 * m_pairs),
        arg(pairs, pairs_len),
        arg(out, out_dim * m_pairs),
        w_base,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        fmt.block_elems,
        fmt.block_bytes,
        fmt.kind,
        by_pair,
        n_used,
    );
}

/// One grouped expert matmul for the Q4_K expert layer.
pub fn launch_matmul_q4k_grouped(
    client: &Client,
    w: &Handle,
    w_words: usize,
    y: &Handle,
    ys: &Handle,
    pairs: &Handle,
    pairs_len: usize,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    pair_start: usize,
    n_tokens: usize,
    m_pairs: usize,
    w_base: usize,
    by_pair: u32,
    n_used: usize,
) {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535);
    let tiles = n_tokens.div_ceil(TOKENS_PER_TILE) as u32;
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, tiles.max(1));
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    let vectors = w_words / 4;
    matmul_q4k_grouped::launch(
        client,
        count,
        dim,
        arg(w, vectors),
        arg(y, in_dim * m_pairs),
        arg(ys, in_dim / 32 * m_pairs),
        arg(pairs, pairs_len),
        arg(out, out_dim * m_pairs),
        w_base / 16,
        out_dim,
        in_dim,
        pair_start,
        n_tokens,
        by_pair,
        n_used,
    );
}

pub struct Ops;

impl Ops {
    /// Quantized matvec: `out[r] = dot(dequant(w row r), y)`, where `y` is the
    /// Q8-quantized activation vector and `ys` its per-32-element block
    /// scales (`Ops::quantize_q8`). `QuantFormat::F32` takes the unquantized
    /// activation vector in `y` instead.
    pub fn matvec(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
    ) {
        launch_matvec(client, fmt, w, y, ys, out, out_dim, in_dim);
    }

    /// Quantized matvec with companion row scales (Elastic formats).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_scaled(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        scale: &Handle,
        scale_len: usize,
        scale_base1: usize,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
    ) {
        launch_matvec_scaled(
            client,
            fmt,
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
    }

    /// Batched IQ matvec over several expert slots of one arena tensor.
    /// `slots` is a device u32 array; expert `e`'s rows start at byte offset
    /// `slots[e] * slot_bytes` in `w`, activation at 0 (`act_stride == 0`,
    /// shared x) or `e * in_dim`.
    pub fn matvec_iq_slots(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        slots: &Handle,
        n_experts: usize,
        slot_bytes: usize,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        act_stride: usize,
    ) {
        let t = iq_tables(client, fmt.kind);
        let total_rows = n_experts * out_dim;
        let groups = total_rows.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
        let gx = groups.min(65535);
        let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
        let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
        let y_len = if act_stride == 0 {
            in_dim
        } else {
            n_experts * in_dim
        };

        matvec_iq_slots::launch(
            client,
            count,
            dim,
            arg(w, total_rows * fmt.row_words(in_dim)),
            arg(&t.grid64, 1),
            arg(&t.grid32, 1),
            arg(&t.signs, 32),
            arg(&t.vals, 16),
            arg(slots, n_experts),
            arg(y, y_len),
            arg(ys, y_len / 32),
            arg(out, total_rows),
            n_experts,
            out_dim,
            in_dim,
            fmt.kind,
            fmt.block_bytes,
            slot_bytes,
            act_stride,
        );
    }

    /// Batched quantized matmul (prefill GEMM shape): `out[t * out_dim + r] =
    /// dot(dequant(w row r), y[t])` for `m` activation vectors laid out
    /// contiguously in `y` / `ys` (token-major). Each workgroup unpacks a weight
    /// chunk once and reuses it across a tile of tokens. Decode keeps using
    /// `matvec`.
    pub fn matmul(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        launch_matmul(client, fmt, w, y, ys, out, out_dim, in_dim, m);
    }

    /// Batched quantized matmul with companion row scales (Elastic formats).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_scaled(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        scale: &Handle,
        scale_len: usize,
        scale_base1: usize,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        launch_matmul_scaled(
            client,
            fmt,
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
    }

    /// Batched F32 matmul: f32 weights and f32 activations, 4-token tile.
    pub fn matmul_f32(
        client: &Client,
        w: &Handle,
        x: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        launch_matmul_f32(client, w, x, out, out_dim, in_dim, m);
    }

    /// Whether the all-experts EQ1 prefill GEMM covers this shape.
    pub fn eq1_group_fma_covers(out_dim: usize, in_dim: usize) -> bool {
        crate::eq1_group_fma_covers(out_dim, in_dim)
    }

    /// All-experts EQ1 prefill GEMM over f32 activations.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_eq1_grouped_all(
        client: &Client,
        w: &Handle,
        w_words: usize,
        scale: &Handle,
        scale_len: usize,
        x: &Handle,
        x_len: usize,
        pairs: &Handle,
        pairs_len: usize,
        starts: &Handle,
        starts_len: usize,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        n_expert: usize,
        slice_bytes: usize,
        w_base0: usize,
        m_pairs: usize,
        by_pair: u32,
        n_used: usize,
    ) {
        crate::eq_group_fma::launch_all(
            client,
            w,
            w_words,
            scale,
            scale_len,
            x,
            x_len,
            pairs,
            pairs_len,
            starts,
            starts_len,
            out,
            out_dim,
            in_dim,
            n_expert,
            slice_bytes,
            w_base0,
            m_pairs,
            by_pair,
            n_used,
        );
    }

    /// Big-tile Elastic prefill GEMM: dequantized weights staged once per
    /// 128-token tile, f32 activations.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_eq_fma(
        client: &Client,
        kind: u32,
        w: &Handle,
        scale: &Handle,
        scale_len: usize,
        scale_base1: usize,
        x: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        let tab = eq_tab(client);
        crate::eq_fma::launch(
            client,
            w,
            &tab,
            scale,
            scale_len,
            scale_base1,
            x,
            out,
            out_dim,
            in_dim,
            m,
            kind,
        );
    }

    /// One routed expert's batched IQ matmul over its pair list.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_iq_grouped(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        w_words: usize,
        y: &Handle,
        ys: &Handle,
        pairs: &Handle,
        pairs_len: usize,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        pair_start: usize,
        n_tokens: usize,
        m_pairs: usize,
        w_base: usize,
        by_pair: u32,
        n_used: usize,
    ) {
        launch_matmul_iq_grouped(
            client, fmt, w, w_words, y, ys, pairs, pairs_len, out, out_dim, in_dim, pair_start,
            n_tokens, m_pairs, w_base, by_pair, n_used,
        );
    }

    /// One routed expert's batched Q4_K matmul over its pair list.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q4k_grouped(
        client: &Client,
        w: &Handle,
        w_words: usize,
        y: &Handle,
        ys: &Handle,
        pairs: &Handle,
        pairs_len: usize,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        pair_start: usize,
        n_tokens: usize,
        m_pairs: usize,
        w_base: usize,
        by_pair: u32,
        n_used: usize,
    ) {
        launch_matmul_q4k_grouped(
            client, w, w_words, y, ys, pairs, pairs_len, out, out_dim, in_dim, pair_start,
            n_tokens, m_pairs, w_base, by_pair, n_used,
        );
    }

    /// One routed Elastic expert's batched matmul over its pair list.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_eq_grouped(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        w_words: usize,
        scale: &Handle,
        scale_len: usize,
        scale_base1: usize,
        y: &Handle,
        ys: &Handle,
        pairs: &Handle,
        pairs_len: usize,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        pair_start: usize,
        n_tokens: usize,
        m_pairs: usize,
        w_base: usize,
        by_pair: u32,
        n_used: usize,
    ) {
        launch_matmul_eq_grouped(
            client,
            fmt,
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
    }

    /// Q4_K / Q5_K / Q6_K / Q2_0 / PQ2_0 prefill tile: f32 activations, packed
    /// weights, shared K-slice. [`prefill_gemm_covers`] is the shape gate.
    /// Ragged shapes and every other format stay on [`Self::matmul`]. Q2_0 and
    /// PQ2_0 callers round the activation to Q8 first; the tile does not.
    pub fn kq_fma(
        client: &Client,
        fmt: QuantFormat,
        w: &Handle,
        a: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        let tag = match fmt {
            QuantFormat::Q4_K => crate::kq_fma::FMT_Q4K,
            QuantFormat::Q5_K => crate::kq_fma::FMT_Q5K,
            QuantFormat::Q6_K => crate::kq_fma::FMT_Q6K,
            QuantFormat::Q2_0 => crate::kq_fma::FMT_Q2_0,
            QuantFormat::PQ2_0 => crate::kq_fma::FMT_PQ2_0,
            _ => panic!("kq_fma does not cover {}", fmt.name),
        };
        if crate::kq_fma::covers(out_dim, in_dim) {
            crate::kq_fma::launch(client, w, a, out, out_dim, in_dim, m, tag);
        } else {
            crate::kq_fma::short_launch(client, w, a, out, out_dim, in_dim, m, tag);
        }
    }

    /// Big 128×64 tile, or the short-row kernel for projections narrower than 64.
    pub fn prefill_gemm_covers(out_dim: usize, in_dim: usize, m: usize) -> bool {
        crate::kq_fma::covers(out_dim, in_dim) || crate::kq_fma::short_covers(out_dim, in_dim, m)
    }

    pub fn kq_fma_q4k(
        client: &Client,
        w: &Handle,
        a: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        Self::kq_fma(client, QuantFormat::Q4_K, w, a, out, out_dim, in_dim, m);
    }

    /// `true` when [`Self::kq_fma`] can take the shape (N multiple of 64,
    /// K multiple of the 256-element superblock).
    pub fn q4k_tile_covers(out_dim: usize, in_dim: usize) -> bool {
        crate::kq_fma::covers(out_dim, in_dim)
    }

    /// Q4_K-only convenience wrapper (used by early perf probes).
    pub fn matmul_q4k(
        client: &Client,
        w: &Handle,
        y: &Handle,
        ys: &Handle,
        out: &Handle,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) {
        launch_matmul_q4k(client, w, y, ys, out, out_dim, in_dim, m);
    }

    /// Q8-quantize `n` activation values (a multiple of 32) into `y` (int8
    /// in i32 lanes) and `ys` (one f32 scale per 32-element block).
    pub fn quantize_q8(client: &Client, x: &Handle, y: &Handle, ys: &Handle, n: usize) {
        let (count, block) = grid(n / 32);

        quantize_q8::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(y, n / 4),
            arg(ys, n / 32),
            n,
        );
    }

    /// Write the f32 values [`Self::quantize_q8`] rounded to. `n` is a multiple
    /// of 32, the same count that was quantized.
    pub fn dequant_q8(client: &Client, y: &Handle, ys: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        dequant_q8::launch(
            client,
            count,
            block,
            arg(y, n),
            arg(ys, n / 32),
            arg(out, n),
            n,
        );
    }

    /// Q2_0 or PQ2_0 embedding row. `fmt` supplies the block geometry.
    pub fn embed_q2(
        client: &Client,
        fmt: QuantFormat,
        ids: &Handle,
        ids_len: usize,
        idx: usize,
        w: &Handle,
        w_words: usize,
        out: &Handle,
        dim: usize,
    ) {
        let nslice = dim / 32;
        let groups = nslice.div_ceil(64).max(1);
        let gx = groups.min(65535);
        let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);

        embed_q2bits::launch(
            client,
            count,
            CubeDim::new_1d(64),
            arg(ids, ids_len),
            idx,
            arg(w, w_words),
            arg(out, dim),
            dim,
            fmt.block_elems,
            fmt.block_bytes,
        );
    }

    pub fn embed_q6k(
        client: &Client,
        ids: &Handle,
        ids_len: usize,
        idx: usize,
        w: &Handle,
        w_words: usize,
        out: &Handle,
        dim: usize,
    ) {
        let (count, dim_block) = grid(dim / 8);

        embed_q6k::launch(
            client,
            count,
            dim_block,
            arg(ids, ids_len),
            idx,
            arg(w, w_words),
            arg(out, dim),
            dim,
        );
    }

    pub fn rms_norm_heads(
        client: &Client,
        x: &Handle,
        w: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        eps: f32,
    ) {
        let count = CubeCount::Static(n_heads as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        rms_norm_heads::launch(
            client,
            count,
            block,
            arg(x, n_heads * in_stride),
            arg(w, dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            in_stride,
            eps,
        );
    }

    pub fn l2norm_heads(
        client: &Client,
        x: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        eps: f32,
        scale: f32,
    ) {
        let count = CubeCount::Static(n_heads as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        l2norm_heads::launch(
            client,
            count,
            block,
            arg(x, n_heads * dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            eps,
            scale,
        );
    }

    pub fn hc_rms_norm(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        let count = CubeCount::Static(hc as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        hc_rms_norm::launch(
            client,
            count,
            block,
            arg(x, hc * ne),
            arg(norm, hc * ne),
            arg(out, hc * ne),
            hc,
            ne,
            eps,
        );
    }

    pub fn hc_rms_norm_q8(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        y: &Handle,
        ys: &Handle,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        let count = CubeCount::Static(hc as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        hc_rms_norm_q8::launch(
            client,
            count,
            block,
            arg(x, hc * ne),
            arg(norm, hc * ne),
            arg(out, hc * ne),
            arg(y, hc * ne),
            arg(ys, hc * ne / 32),
            hc,
            ne,
            eps,
        );
    }

    pub fn hc_lo_act(client: &Client, buf: &Handle, scale: f32, n: usize) {
        let (count, block) = grid(n);

        hc_lo_act::launch(client, count, block, arg(buf, n), scale, n);
    }

    pub fn hc_gate_sum(
        client: &Client,
        xn: &Handle,
        gate: &Handle,
        out: &Handle,
        hc: usize,
        ne: usize,
        scale: f32,
    ) {
        let (count, block) = grid(ne);

        hc_gate_sum::launch(
            client,
            count,
            block,
            arg(xn, hc * ne),
            arg(gate, hc * ne),
            arg(out, ne),
            hc,
            ne,
            scale,
        );
    }

    pub fn hc_combine(
        client: &Client,
        res: &Handle,
        sub: &Handle,
        inject: &Handle,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) {
        let (count, block) = grid(hc * ne);

        hc_combine::launch(
            client,
            count,
            block,
            arg(res, hc * ne),
            arg(sub, ne),
            arg(inject, hc),
            hc,
            ne,
            inv_hc,
        );
    }

    /// Batched [`Self::hc_rms_norm_q8`] over `count` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_rms_norm_q8_batch(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        y: &Handle,
        ys: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        let n = count * hc * ne;
        hc_rms_norm_q8_batch::launch(
            client,
            CubeCount::Static((count * hc) as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, n),
            arg(norm, hc * ne),
            arg(out, n),
            arg(y, n),
            arg(ys, n / 32),
            count,
            hc,
            ne,
            eps,
        );
    }

    pub fn hc_gate_sum_batch(
        client: &Client,
        xn: &Handle,
        gate: &Handle,
        out: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        scale: f32,
    ) {
        let (grid_count, block) = grid(count * ne);
        hc_gate_sum_batch::launch(
            client,
            grid_count,
            block,
            arg(xn, count * hc * ne),
            arg(gate, count * hc * ne),
            arg(out, count * ne),
            count,
            hc,
            ne,
            scale,
        );
    }

    pub fn hc_combine_batch(
        client: &Client,
        res: &Handle,
        sub: &Handle,
        inject: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) {
        let (grid_count, block) = grid(count * hc * ne);
        hc_combine_batch::launch(
            client,
            grid_count,
            block,
            arg(res, count * hc * ne),
            arg(sub, count * ne),
            arg(inject, count * hc),
            count,
            hc,
            ne,
            inv_hc,
        );
    }

    /// Batched [`Self::rms_norm_heads`] over `count` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_heads_batch(
        client: &Client,
        x: &Handle,
        w: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        row_stride: usize,
        eps: f32,
    ) {
        rms_norm_heads_batch::launch(
            client,
            CubeCount::Static((count * n_heads) as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, count * row_stride),
            arg(w, dim),
            arg(out, count * n_heads * dim),
            count,
            n_heads,
            dim,
            in_stride,
            row_stride,
            eps,
        );
    }

    /// Batched [`Self::rope_tail_apply`] over `count` tokens starting at `start`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_tail_apply_batch(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        start: usize,
        count: usize,
        freq_base: f32,
    ) {
        let total = count * n_heads * rope_dim / 2;
        let (grid_count, block) = grid(total);
        rope_tail_apply_batch::launch(
            client,
            grid_count,
            block,
            arg(x, count * n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            start,
            count,
            freq_base,
        );
    }

    pub fn attn_gate_batch(
        client: &Client,
        attn: &Handle,
        qfull: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        let q_rows = n_heads * head_dim;
        let (grid_count, block) = grid(count * q_rows);
        attn_gate_batch::launch(
            client,
            grid_count,
            block,
            arg(attn, count * q_rows),
            arg(qfull, count * 2 * q_rows),
            arg(out, count * q_rows),
            count,
            n_heads,
            head_dim,
        );
    }

    pub fn kv_store_chunk(
        client: &Client,
        k: &Handle,
        v: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        pos0: usize,
        row: usize,
        count: usize,
        capacity: usize,
    ) {
        let (grid_count, block) = grid(count * row);
        kv_store_chunk::launch(
            client,
            grid_count,
            block,
            arg(k, count * row),
            arg(v, count * row),
            arg(kcache, capacity * row),
            arg(vcache, capacity * row),
            pos0,
            row,
            count,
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

    pub fn rope_apply(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) {
        let total = n_heads * (rope_dim / 2);
        let (count, block) = grid(total);

        rope_apply::launch(
            client,
            count,
            block,
            arg(x, n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
        );
    }

    pub fn rope_tail_apply(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) {
        let total = n_heads * (rope_dim / 2);
        let (count, block) = grid(total);

        rope_tail_apply::launch(
            client,
            count,
            block,
            arg(x, n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
        );
    }

    pub fn kv_store(
        client: &Client,
        k: &Handle,
        v: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        pos: usize,
        n_kv: usize,
        head_dim: usize,
        ctx: usize,
    ) {
        let total = n_kv * head_dim;
        let (count, block) = grid(total);

        kv_store::launch(
            client,
            count,
            block,
            arg(k, total),
            arg(v, total),
            arg(kcache, ctx * total),
            arg(vcache, ctx * total),
            pos,
            n_kv,
            head_dim,
        );
    }

    pub fn attn_scores(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        scores: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
    ) {
        let count = CubeCount::Static(seq_len as u32, n_heads as u32, 1);
        let block = CubeDim::new_1d(64);

        attn_scores::launch(
            client,
            count,
            block,
            arg(q, n_heads * head_dim),
            arg(kcache, ctx * n_kv * head_dim),
            arg(scores, n_heads * ctx),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
        );
    }

    pub fn attn_softmax(
        client: &Client,
        scores: &Handle,
        n_heads: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) {
        let (count, block) = grid(n_heads);

        attn_softmax::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            n_heads,
            seq_len,
            ctx,
            t0,
        );
    }

    pub fn attn_output(
        client: &Client,
        scores: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);

        attn_output::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            arg(vcache, ctx * n_kv * head_dim),
            arg(out, total),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
        );
    }

    /// Paged attention scores: keys read through `table` (logical block ->
    /// physical slot). `ctx` is the capacity in tokens (`slots * block_tokens`).
    pub fn attn_scores_paged(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        scores: &Handle,
        table: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
        block_tokens: usize,
    ) {
        let count = CubeCount::Static(seq_len as u32, n_heads as u32, 1);
        let block = CubeDim::new_1d(64);

        attn_scores_paged::launch(
            client,
            count,
            block,
            arg(q, n_heads * head_dim),
            arg(kcache, ctx * n_kv * head_dim),
            arg(scores, n_heads * ctx),
            arg(table, 0),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
            block_tokens,
        );
    }

    /// Paged attention output: `scores * vcache` through `table`.
    pub fn attn_output_paged(
        client: &Client,
        scores: &Handle,
        vcache: &Handle,
        out: &Handle,
        table: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
        block_tokens: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);

        attn_output_paged::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            arg(vcache, ctx * n_kv * head_dim),
            arg(out, total),
            arg(table, 0),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
            block_tokens,
        );
    }

    /// Gated short convolution for one token. See [`crate::lfm3`].
    pub fn short_conv(
        client: &Client,
        bcx: &Handle,
        state: &Handle,
        conv: &Handle,
        out: &Handle,
        channels: usize,
        kk: usize,
    ) {
        crate::lfm3::launch_short_conv(client, bcx, state, conv, out, channels, kk);
    }

    /// Gated short convolution for a whole chunk. See [`crate::lfm3::short_conv_chunk`].
    pub fn short_conv_chunk(
        client: &Client,
        bcx: &Handle,
        state: &Handle,
        conv: &Handle,
        out: &Handle,
        channels: usize,
        kk: usize,
        count: usize,
    ) {
        crate::lfm3::launch_short_conv_chunk(client, bcx, state, conv, out, channels, kk, count);
    }

    /// In-place RMS and interleaved RoPE over a token-major chunk.
    pub fn rms_rope_batch(
        client: &Client,
        x: &Handle,
        w: &Handle,
        freq: &Handle,
        count: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        start: usize,
        theta: f32,
        eps: f32,
    ) {
        crate::lfm3::launch_rms_rope_batch(
            client, x, w, freq, count, n_heads, head_dim, rope_dim, start, theta, eps,
        );
    }

    /// Store one chunk of K and V at `start`.
    pub fn kv_store_batch(
        client: &Client,
        k: &Handle,
        v: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        count: usize,
        n_kv: usize,
        head_dim: usize,
        start: usize,
        cache_len: usize,
    ) {
        crate::lfm3::launch_kv_store_batch(
            client, k, v, kcache, vcache, count, n_kv, head_dim, start, cache_len,
        );
    }

    /// Per-head sigmoid over a token-major chunk. `attn` and `out` may alias.
    pub fn head_sigmoid_batch(
        client: &Client,
        attn: &Handle,
        logit: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        crate::lfm3::launch_head_gate_batch(client, attn, logit, out, count, n_heads, head_dim);
    }

    /// Sliding-window attention for a chunk. `head_dim` must be at most 128.
    pub fn window_attn(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        start: usize,
        window: usize,
        scale: f32,
        cache_len: usize,
    ) {
        crate::lfm3::launch_window_attn(
            client, q, kcache, vcache, out, count, n_heads, n_kv, head_dim, start, window, scale,
            cache_len,
        );
    }

    /// Interleaved RoPE with a per-pair divisor. See [`crate::lfm3`].
    pub fn rope_norm(
        client: &Client,
        x: &Handle,
        freq: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        crate::lfm3::launch_rope_norm(client, x, freq, n_heads, head_dim, rope_dim, pos, theta);
    }

    /// Per-head sigmoid gate: one logit broadcast across the head.
    pub fn head_sigmoid(
        client: &Client,
        attn: &Handle,
        logit: &Handle,
        out: &Handle,
        n_heads: usize,
        head_dim: usize,
    ) {
        crate::lfm3::launch_head_gate(client, attn, logit, out, n_heads, head_dim);
    }

    /// One-token causal attention through cubek. Same operands as
    /// `attn_scores` + `attn_softmax` + `attn_output`, without the score
    /// buffer: the Q-gate is still applied by the caller.
    pub fn attn_cubek(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
        scratch: &mut crate::attention::DecodeScratch,
    ) -> Result<(), String> {
        crate::attention::decode_attention(
            client, q, kcache, vcache, out, n_heads, n_kv, head_dim, seq_len, scale, scratch,
        )
    }

    /// Causal attention for a prefill chunk. `q` and `out` are
    /// `[n_queries, n_heads, head_dim]`, the queries sitting in the last
    /// `n_queries` positions of the `seq_len` cache prefix. The Q-gate stays
    /// with the caller.
    pub fn attn_cubek_prefill(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        n_queries: usize,
        seq_len: usize,
        scale: f32,
        scratch: &mut crate::attention::DecodeScratch,
    ) -> Result<(), String> {
        crate::attention::prefill_attention(
            client, q, kcache, vcache, out, n_heads, n_kv, head_dim, n_queries, seq_len, scale,
            scratch,
        )
    }

    pub fn attn_gate(
        client: &Client,
        attn: &Handle,
        qfull: &Handle,
        out: &Handle,
        n_heads: usize,
        head_dim: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);

        attn_gate::launch(
            client,
            count,
            block,
            arg(attn, total),
            arg(qfull, n_heads * head_dim * 2),
            arg(out, total),
            n_heads,
            head_dim,
        );
    }

    pub fn conv1d_silu(
        client: &Client,
        qkv: &Handle,
        ring: &Handle,
        wconv: &Handle,
        qout: &Handle,
        kout: &Handle,
        vout: &Handle,
        pos: usize,
        channels: usize,
        key_dim: usize,
    ) {
        let (count, block) = grid(channels);

        conv1d_silu::launch(
            client,
            count,
            block,
            arg(qkv, channels),
            arg(ring, 4 * channels),
            arg(wconv, 4 * channels),
            arg(qout, key_dim),
            arg(kout, key_dim),
            arg(vout, channels - 2 * key_dim),
            pos,
            channels,
            key_dim,
        );
    }

    pub fn gdn_gates(
        client: &Client,
        beta_in: &Handle,
        alpha_in: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        decay: &Handle,
        beta: &Handle,
        n_heads: usize,
    ) {
        let (count, block) = grid(n_heads);

        gdn_gates::launch(
            client,
            count,
            block,
            arg(beta_in, n_heads),
            arg(alpha_in, n_heads),
            arg(dt_bias, n_heads),
            arg(a, n_heads),
            arg(decay, n_heads),
            arg(beta, n_heads),
            n_heads,
        );
    }

    pub fn gdn_step(
        client: &Client,
        q: &Handle,
        k: &Handle,
        v: &Handle,
        state: &Handle,
        out: &Handle,
        decay: &Handle,
        beta: &Handle,
        n_v_heads: usize,
        n_k_heads: usize,
        head_dim: usize,
    ) {
        let total = n_v_heads * head_dim;
        let (count, block) = grid(total);

        gdn_step::launch(
            client,
            count,
            block,
            arg(q, total),
            arg(k, total),
            arg(v, total),
            arg(state, n_v_heads * head_dim * head_dim),
            arg(out, total),
            arg(decay, n_v_heads),
            arg(beta, n_v_heads),
            n_v_heads,
            n_k_heads,
            head_dim,
        );
    }

    pub fn gdn_norm(
        client: &Client,
        y: &Handle,
        _inv: &Handle,
        weight: &Handle,
        z: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        eps: f32,
        gate_sigmoid: u32,
    ) {
        let count = CubeCount::Static(n_heads as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        gdn_norm_fused::launch(
            client,
            count,
            block,
            arg(y, n_heads * dim),
            arg(weight, dim),
            arg(z, n_heads * dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            eps,
            gate_sigmoid,
        );
    }

    /// Whole-chunk Gated DeltaNet. The conv is still per token; the state
    /// update is a 32-token lower-triangular solve instead of a scan. `qkv` is
    /// `[count, channels]`, `z` and `out` are `[count, n_v_heads * 128]`,
    /// `beta_in` and `alpha_in` are `[count, n_v_heads]`.
    pub fn gdn_chunk(
        client: &Client,
        qkv: &Handle,
        z: &Handle,
        beta_in: &Handle,
        alpha_in: &Handle,
        ring: &Handle,
        wconv: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        state: &Handle,
        norm_w: &Handle,
        out: &Handle,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) {
        crate::gdn::prefill(
            client,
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
    }

    /// The token-serial chunk kernel. Prefill uses [`Self::gdn_chunk`]; this
    /// stays so the chunked solve can be checked against it.
    pub(crate) fn gdn_chunk_serial(
        client: &Client,
        qkv: &Handle,
        z: &Handle,
        beta_in: &Handle,
        alpha_in: &Handle,
        ring: &Handle,
        wconv: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        state: &Handle,
        norm_w: &Handle,
        out: &Handle,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) {
        gdn_chunk::launch(
            client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(128),
            arg(qkv, count * channels),
            arg(z, count * n_v_heads * 128),
            arg(beta_in, count * n_v_heads),
            arg(alpha_in, count * n_v_heads),
            arg(ring, 4 * channels),
            arg(wconv, channels * 4),
            arg(dt_bias, n_v_heads),
            arg(a, n_v_heads),
            arg(state, n_v_heads * 128 * 128),
            arg(norm_w, 128),
            arg(out, count * n_v_heads * 128),
            start,
            count,
            channels,
            key_dim,
            n_v_heads,
            eps,
            qscale,
            gate_sigmoid,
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

    /// In-place block Hadamard. See [`crate::hadamard`].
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

    /// Tiled GDN value heads to the grouped order a folded `ssm_out` expects.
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

    /// Copy `n` floats from `src[src_off]` to `dst[dst_off]`.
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
