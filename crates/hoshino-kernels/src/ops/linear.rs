//! Linear layers: quantized matvec/matmul, embeddings, and FMA paths.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use cubecl_common::device::ServiceId;
use hoshino_num::blocks::{
    Q4_K_BLOCK_WORDS, Q5_K_BLOCK_WORDS, Q6K_D_OFF, Q6K_QH_OFF, Q6K_QL_OFF, Q6K_SCALE_OFF,
    Q6_K_BLOCK_BYTES, VALUES, dot_q4k_chunk, dot_q5k_chunk, dot_q6k_chunk, iq1s_grid, iq2s_grid,
    iq2xs_grid, iq2xxs_grid, iq3s_grid, iq3xxs_grid, ksigns_iq2xs,
};
use hoshino_num::{
    QuantFormat, f16_word_at, i8_from_bits, iq1_m_chunk4, iq1_s_chunk4, iq2_s_chunk4, iq2_xs_chunk4,
    q8_f32, iq2_xxs_chunk4, iq3_s_chunk4, iq3_xxs_chunk4, iq4_xs_chunk4, load_pq2_slice,
    load_q4_0_word, load_q8_0_word, store_pq2_slice, word_at,
};

use super::iq_mmq;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::linear_legacy::*;
use super::{arg, clamp_row, grid, ROWS_PER_GROUP, ROWS_PER_LANE};
use super::iq1s_mmq;

const TOKENS_PER_TILE: usize = 4;

#[cube(launch)]
pub fn matvec_q8_0(
    w: &[u32],
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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

/// `count` Q2_0 / PQ2_0 embedding rows into `out` starting at `out[0]`.
#[cube(launch)]
pub fn embed_q2bits_batch(
    ids: &[u32],
    start: usize,
    w: &[u32],
    out: &mut [f32],
    dim: usize,
    elems: usize,
    block_bytes: usize,
    count: usize,
) {
    let slice = CUBE_POS_X as usize * 64usize + UNIT_POS_X as usize;
    let nslice = dim / 32usize;
    if slice < nslice * count {
        let t = slice / nslice;
        let s = slice % nslice;
        let row = ids[start + t] as usize;
        let per = elems / 32usize;
        let b = s / per;
        let si = s % per;
        let nb = dim / elems;
        let base = row * nb * block_bytes + b * block_bytes;
        store_pq2_slice(load_pq2_slice(w, base, si), out, t * dim + b * elems);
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
pub fn embed_q6k_batch(
    ids: &[u32],
    start: usize,
    w: &[u32],
    out: &mut [f32],
    dim: usize,
    count: usize,
) {
    let e = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if e < dim * count {
        let t = e / dim;
        let jj = e % dim;
        let row = ids[start + t] as usize;
        let nb = dim / 256usize;
        let b = jj / 256usize;
        let j = jj % 256usize;
        let block_byte = row * nb * Q6_K_BLOCK_BYTES + b * Q6_K_BLOCK_BYTES;
        let half = j / 128usize;
        let r = j % 128usize;
        let seg = r / 32usize;
        let l = r % 32usize;
        let ql_off = block_byte + Q6K_QL_OFF + half * 64usize + l + (seg % 2usize) * 32usize;
        let ql_byte = word_at(w, ql_off) & 0xFFu32;
        let qlo = if seg >= 2usize { ql_byte >> 4u32 } else { ql_byte & 0x0Fu32 };
        let qh_byte = word_at(w, block_byte + Q6K_QH_OFF + half * 32usize + l) & 0xFFu32;
        let qh2 = (qh_byte >> u32::cast_from(seg * 2usize)) & 0x03u32;
        let q = i32::cast_from(qlo | (qh2 << 4u32)) - 32;
        let sc_idx = half * 8usize + seg * 2usize + l / 16usize;
        let sc = i8_from_bits(word_at(w, block_byte + Q6K_SCALE_OFF + sc_idx));
        let d = f16_word_at(w, block_byte + Q6K_D_OFF);
        out[e] = d * sc * f32::cast_from(q);
    }
}

#[cube(launch)]
pub fn embed_q6k(ids: &[u32], idx: usize, w: &[u32], out: &mut [f32], dim: usize) {
    let e = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if e < dim {
        let row = ids[idx] as usize;
        let nb = dim / 256usize;
        let b = e / 256usize;
        let j = e % 256usize;
        let block_byte = row * nb * Q6_K_BLOCK_BYTES + b * Q6_K_BLOCK_BYTES;
        let half = j / 128usize;
        let r = j % 128usize;
        let seg = r / 32usize;
        let l = r % 32usize;
        let ql_off = block_byte + Q6K_QL_OFF + half * 64usize + l + (seg % 2usize) * 32usize;
        let ql_byte = word_at(w, ql_off) & 0xFFu32;
        let qlo = if seg >= 2usize { ql_byte >> 4u32 } else { ql_byte & 0x0Fu32 };
        let qh_byte = word_at(w, block_byte + Q6K_QH_OFF + half * 32usize + l) & 0xFFu32;
        let qh2 = (qh_byte >> u32::cast_from(seg * 2usize)) & 0x03u32;
        let q = i32::cast_from(qlo | (qh2 << 4u32)) - 32;
        let sc_idx = half * 8usize + seg * 2usize + l / 16usize;
        let sc = i8_from_bits(word_at(w, block_byte + Q6K_SCALE_OFF + sc_idx));
        let d = f16_word_at(w, block_byte + Q6K_D_OFF);
        out[b * 256usize + j] = d * sc * f32::cast_from(q);
    }
}

/// Batched quantized matmul. A workgroup owns two output rows and a tile of
/// [`TOKENS_PER_TILE`] tokens: the weight chunk is loaded once and dotted
/// against every live token in the tile. Prefill therefore does not reload
/// the row per token, and nothing writes a dequantized weight tensor.
#[cube(launch)]
pub fn matmul_q4k(
    w: &[u32],
    y: &[u32],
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
        let base0 = row * nb * Q4_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q4_K_BLOCK_WORDS;
        let g = lane % 4usize;
        let stride = in_dim / 32usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;
        let mut b = lane / 4usize;
        while b < nb {
            let wb0 = base0 + b * Q4_K_BLOCK_WORDS;
            let wb1 = base1 + b * Q4_K_BLOCK_WORDS;
            let chunk = b * 4usize + g;
            let soff = chunk * 2usize;
            a0 += dot_q4k_chunk(w, wb0, g, y, ys, t0 * stride + soff);
            u0 += dot_q4k_chunk(w, wb1, g, y, ys, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += dot_q4k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u1 += dot_q4k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += dot_q4k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u2 += dot_q4k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += dot_q4k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u3 += dot_q4k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            b += 16usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(u0);
        let v1 = plane_sum(u1);
        let v2 = plane_sum(u2);
        let v3 = plane_sum(u3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = v0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = v1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = v2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = v3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q5k(
    w: &[u32],
    y: &[u32],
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
        let base0 = row * nb * Q5_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q5_K_BLOCK_WORDS;
        let g = lane % 4usize;
        let stride = in_dim / 32usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;
        let mut b = lane / 4usize;
        while b < nb {
            let wb0 = base0 + b * Q5_K_BLOCK_WORDS;
            let wb1 = base1 + b * Q5_K_BLOCK_WORDS;
            let chunk = b * 4usize + g;
            let soff = chunk * 2usize;
            a0 += dot_q5k_chunk(w, wb0, g, y, ys, t0 * stride + soff);
            u0 += dot_q5k_chunk(w, wb1, g, y, ys, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += dot_q5k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u1 += dot_q5k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += dot_q5k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u2 += dot_q5k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += dot_q5k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u3 += dot_q5k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            b += 16usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(u0);
        let v1 = plane_sum(u1);
        let v2 = plane_sum(u2);
        let v3 = plane_sum(u3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = v0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = v1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = v2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = v3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q6k(
    w: &[u32],
    y: &[u32],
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
        let base0 = row * nb * Q6_K_BLOCK_BYTES;
        let base1 = row2 * nb * Q6_K_BLOCK_BYTES;
        let g = lane % 4usize;
        let stride = in_dim / 32usize;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut u0 = 0.0f32;
        let mut u1 = 0.0f32;
        let mut u2 = 0.0f32;
        let mut u3 = 0.0f32;
        let mut b = lane / 4usize;
        while b < nb {
            let wb0 = base0 + b * Q6_K_BLOCK_BYTES;
            let wb1 = base1 + b * Q6_K_BLOCK_BYTES;
            let chunk = b * 4usize + g;
            let soff = chunk * 2usize;
            a0 += dot_q6k_chunk(w, wb0, g, y, ys, t0 * stride + soff);
            u0 += dot_q6k_chunk(w, wb1, g, y, ys, t0 * stride + soff);
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                a1 += dot_q6k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u1 += dot_q6k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                a2 += dot_q6k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u2 += dot_q6k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                a3 += dot_q6k_chunk(w, wb0, g, y, ys, t * stride + soff);
                u3 += dot_q6k_chunk(w, wb1, g, y, ys, t * stride + soff);
            }
            b += 16usize;
        }
        let s0 = plane_sum(a0);
        let s1 = plane_sum(a1);
        let s2 = plane_sum(a2);
        let s3 = plane_sum(a3);
        let v0 = plane_sum(u0);
        let v1 = plane_sum(u1);
        let v2 = plane_sum(u2);
        let v3 = plane_sum(u3);
        if lane == 0usize {
            out[t0 * out_dim + row] = s0;
            out[t0 * out_dim + row2] = v0;
            if t0 + 1usize < m {
                let t = t0 + 1usize;
                out[t * out_dim + row] = s1;
                out[t * out_dim + row2] = v1;
            }
            if t0 + 2usize < m {
                let t = t0 + 2usize;
                out[t * out_dim + row] = s2;
                out[t * out_dim + row2] = v2;
            }
            if t0 + 3usize < m {
                let t = t0 + 3usize;
                out[t * out_dim + row] = s3;
                out[t * out_dim + row2] = v3;
            }
        }
    }
}

#[cube(launch)]
pub fn matmul_q8_0(
    w: &[u32],
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
                * (f0 * q8_f32(v0, 0usize)
                    + f1 * q8_f32(v0, 1usize)
                    + f2 * q8_f32(v0, 2usize)
                    + f3 * q8_f32(v0, 3usize));
            a1 += scale1
                * (f0 * q8_f32(v1, 0usize)
                    + f1 * q8_f32(v1, 1usize)
                    + f2 * q8_f32(v1, 2usize)
                    + f3 * q8_f32(v1, 3usize));
            a2 += scale2
                * (f0 * q8_f32(v2, 0usize)
                    + f1 * q8_f32(v2, 1usize)
                    + f2 * q8_f32(v2, 2usize)
                    + f3 * q8_f32(v2, 3usize));
            a3 += scale3
                * (f0 * q8_f32(v3, 0usize)
                    + f1 * q8_f32(v3, 1usize)
                    + f2 * q8_f32(v3, 2usize)
                    + f3 * q8_f32(v3, 3usize));
            c0 += scale0
                * (g0 * q8_f32(v0, 0usize)
                    + g1 * q8_f32(v0, 1usize)
                    + g2 * q8_f32(v0, 2usize)
                    + g3 * q8_f32(v0, 3usize));
            c1 += scale1
                * (g0 * q8_f32(v1, 0usize)
                    + g1 * q8_f32(v1, 1usize)
                    + g2 * q8_f32(v1, 2usize)
                    + g3 * q8_f32(v1, 3usize));
            c2 += scale2
                * (g0 * q8_f32(v2, 0usize)
                    + g1 * q8_f32(v2, 1usize)
                    + g2 * q8_f32(v2, 2usize)
                    + g3 * q8_f32(v2, 3usize));
            c3 += scale3
                * (g0 * q8_f32(v3, 0usize)
                    + g1 * q8_f32(v3, 1usize)
                    + g2 * q8_f32(v3, 2usize)
                    + g3 * q8_f32(v3, 3usize));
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
    y: &[u32],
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
    w: &[u32],
    y: &[u32],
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
        let g = lane % 4usize;
        let base0 = w_base + row * nb * Q4_K_BLOCK_WORDS;
        let base1 = w_base + row2 * nb * Q4_K_BLOCK_WORDS;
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
        let mut b = lane / 4usize;
        while b < nb {
            let wb0 = base0 + b * Q4_K_BLOCK_WORDS;
            let wb1 = base1 + b * Q4_K_BLOCK_WORDS;
            let chunk = b * 4usize + g;
            let soff = chunk * 2usize;
            a0 += dot_q4k_chunk(w, wb0, g, y, ys, r0 * stride + soff);
            a1 += dot_q4k_chunk(w, wb0, g, y, ys, r1 * stride + soff);
            a2 += dot_q4k_chunk(w, wb0, g, y, ys, r2 * stride + soff);
            a3 += dot_q4k_chunk(w, wb0, g, y, ys, r3 * stride + soff);
            c0 += dot_q4k_chunk(w, wb1, g, y, ys, r0 * stride + soff);
            c1 += dot_q4k_chunk(w, wb1, g, y, ys, r1 * stride + soff);
            c2 += dot_q4k_chunk(w, wb1, g, y, ys, r2 * stride + soff);
            c3 += dot_q4k_chunk(w, wb1, g, y, ys, r3 * stride + soff);
            b += 16usize;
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
    y: &[u32],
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
        29u32 => iq1_m_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64),
        22u32 => iq2_s_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, grid64),
        _ => iq4_xs_chunk4(w, base, chunk, y, ys, xb0, xb1, xb2, xb3, vals),
    }
}


// ---- launch helpers ----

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
        29 => {
            let g = upload_words(client, &grid64_words(&iq1s_grid));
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
    if super::quant::launch_matvec_quant(client, fmt, w, y, ys, out, out_dim, in_dim) {
        return;
    }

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
        | QuantFormat::IQ1_M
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
        | QuantFormat::IQ1_M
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

impl super::Ops {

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

    pub fn embed_q2_batch(
        client: &Client,
        fmt: QuantFormat,
        ids: &Handle,
        ids_len: usize,
        start: usize,
        w: &Handle,
        w_words: usize,
        out: &Handle,
        dim: usize,
        n_tokens: usize,
    ) {
        let total_slices = (dim / 32) * n_tokens;
        let groups = total_slices.div_ceil(64).max(1);
        let gx = groups.min(65535);
        let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);

        embed_q2bits_batch::launch(
            client,
            count,
            CubeDim::new_1d(64),
            arg(ids, ids_len),
            start,
            arg(w, w_words),
            arg(out, dim * n_tokens),
            dim,
            fmt.block_elems,
            fmt.block_bytes,
            n_tokens,
        );
    }

    pub fn embed_q6k_batch(
        client: &Client,
        ids: &Handle,
        ids_len: usize,
        start: usize,
        w: &Handle,
        w_words: usize,
        out: &Handle,
        dim: usize,
        n_tokens: usize,
    ) {
        let (count, dim_block) = grid(dim * n_tokens);

        embed_q6k_batch::launch(
            client,
            count,
            dim_block,
            arg(ids, ids_len),
            start,
            arg(w, w_words),
            arg(out, dim * n_tokens),
            dim,
            n_tokens,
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
        let (count, dim_block) = grid(dim);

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

    /// Whether the IQ1_S MMQ prefill GEMM covers this shape.
    pub fn iq1s_mmq_covers(out_dim: usize, in_dim: usize) -> bool {
        iq1s_mmq::covers(out_dim, in_dim)
    }

    /// IQ1_S all-experts prefill GEMM: dequantize to shared memory once per BK tile,
    /// reuse across BM=16 tokens. Shape gate is [`Self::iq1s_mmq_covers`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_iq1s_mmq_grouped(
        client: &Client,
        w: &Handle,
        w_words: usize,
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
        let t = iq_tables(client, 19);
        iq1s_mmq::launch_all(
            client,
            w,
            w_words,
            &t.grid64,
            1,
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

    /// Generalized IQ MMQ prefill GEMM supporting kinds 16/17/19/22/29.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_iq_mmq_grouped(
        client: &Client,
        kind: u32,
        w: &Handle,
        w_words: usize,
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
        let t = iq_tables(client, kind);
        iq_mmq::launch_all(
            client,
            kind,
            w,
            w_words,
            &t.grid64,
            1,
            &t.signs,
            1,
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

    /// Whether the generalized IQ MMQ covers this shape for the given kind.
    pub fn iq_mmq_covers(kind: u32, out_dim: usize, in_dim: usize) -> bool {
        iq_mmq::block_bytes(kind) > 0 && iq_mmq::covers(out_dim, in_dim)
    }
}
