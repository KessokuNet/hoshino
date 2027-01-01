//! Shared-memory tiled prefill GEMM for K-quant and Q8_0 weights.
//!
//! One workgroup owns [`BN`] output rows and walks the token axis in [`BM`]
//! blocks. Per `BK`-value step the weight tile is dequantized into shared
//! memory once and dotted against every token of the block, so the decode cost
//! is amortized over [`BM`] tokens instead of being paid per token. This is the
//! layout llama.cpp's Vulkan backend uses for large-column matmuls; hoshino's
//! fused per-lane decode amortizes over [`crate::ops::linear`]'s 4-token tile
//! only.
//!
//! Covered now: Q4_K, Q5_K and Q8_0, i.e. the dense projections of a mixed
//! 1-bit expert model.

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::blocks::iq1s_grid;
use hoshino_num::{f16_word_at, q8_f32, word_at};

use crate::ops::arg;

/// Rows per workgroup: two thread groups of `BN` lanes each.
const BN: usize = 128;
/// Tokens per tile: each lane accumulates two groups of four.
const BM: usize = 16;
/// K values staged per step; one 32-value sub-block of a K-quant.
const BK: usize = 32;

const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
/// 1-bit expert format: 50 bytes and eight chunks of 32 values per superblock.
const IQ1_S: u32 = 19;
/// Bytes of one IQ1_S 256-value superblock.
const IQ1_S_BYTES: usize = 50;

pub fn covers(kind: u32, out_dim: usize, in_dim: usize) -> bool {
    matches!(kind, Q4_K | Q5_K | Q8_0 | IQ1_S)
        && out_dim > 0
        && out_dim.is_multiple_of(BN)
        && in_dim > 0
        && in_dim.is_multiple_of(256)
}

/// Byte `off` of the packed weight words.
#[cube]
fn byte_at(w: &[u32], off: usize) -> u32 {
    let word = word_at(w, off - off % 4usize);
    (word >> u32::cast_from((off % 4usize) * 8usize)) & 0xFFu32
}

/// 6-bit scale of sub-block `si` out of the 12 packed bytes at `off`.
#[cube]
fn k4_sc(w: &[u32], off: usize, si: usize) -> f32 {
    if si < 4usize {
        f32::cast_from(byte_at(w, off + si) & 63u32)
    } else {
        let lo = byte_at(w, off + si + 4usize) & 0xFu32;
        let hi = byte_at(w, off + si - 4usize) >> 6u32;
        f32::cast_from(lo | (hi << 4u32))
    }
}

/// 6-bit min of sub-block `si` out of the 12 packed bytes at `off`.
#[cube]
fn k4_mn(w: &[u32], off: usize, si: usize) -> f32 {
    if si < 4usize {
        f32::cast_from(byte_at(w, off + si + 4usize) & 63u32)
    } else {
        let lo = byte_at(w, off + si + 4usize) >> 4u32;
        let hi = byte_at(w, off + si) >> 6u32;
        f32::cast_from(lo | (hi << 4u32))
    }
}

/// Stage one `BK`-value slice of one row into the shared weight tile, whose
/// `stride` is the number of rows it holds.
#[cube]
pub(crate) fn store_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    row: usize,
    row_base: usize,
    step: usize,
    half: usize,
    kind: u32,
    stride: usize,
) {
    let block = step / 8usize;
    let si = step % 8usize;
    let kk0 = half * 16usize;
    if kind == Q8_0 {
        let base = row_base + (block * 8usize + si) * 34usize;
        let d = f16_word_at(w, base);
        #[unroll]
        for l in 0..16usize {
            let v = byte_at(w, base + 2usize + kk0 + l);
            let s = i32::cast_from(v >> 7u32);
            let q = i32::cast_from(v) - s * 256i32;
            ws_sm[(kk0 + l) * stride + row] = d * f32::cast_from(q);
        }
    } else if kind == Q4_K {
        let base = row_base + block * 144usize;
        let d = f16_word_at(w, base);
        let dmin = f16_word_at(w, base + 2usize);
        let dl = d * k4_sc(w, base + 4usize, si);
        let ml = dmin * k4_mn(w, base + 4usize, si);
        let qb = base + 16usize + (si / 2usize) * 32usize;
        #[unroll]
        for l in 0..16usize {
            let kk = kk0 + l;
            let byte = byte_at(w, qb + kk);
            let q = if si % 2usize == 0usize {
                byte & 0xFu32
            } else {
                byte >> 4u32
            };
            ws_sm[kk * stride + row] = dl * f32::cast_from(q) - ml;
        }
    } else {
        let base = row_base + block * 176usize;
        let d = f16_word_at(w, base);
        let dmin = f16_word_at(w, base + 2usize);
        let dl = d * k4_sc(w, base + 4usize, si);
        let ml = dmin * k4_mn(w, base + 4usize, si);
        let qb = base + 48usize + (si / 2usize) * 32usize;
        let qhb = base + 16usize;
        #[unroll]
        for l in 0..16usize {
            let kk = kk0 + l;
            let byte = byte_at(w, qb + kk);
            let low = if si % 2usize == 0usize {
                byte & 0xFu32
            } else {
                byte >> 4u32
            };
            let high = (byte_at(w, qhb + kk) >> u32::cast_from(si)) & 1u32;
            ws_sm[kk * stride + row] = dl * f32::cast_from(low + high * 16u32) - ml;
        }
    }
}

/// Stage half of one IQ1_S chunk (16 of its 32 values) into the shared tile.
///
/// The chunk holds four grid words; `half` selects words `2*half` and
/// `2*half + 1`, i.e. k values `half*16 .. half*16 + 16`. Each value is the
/// grid byte's signed 8-bit code shifted by the chunk's sign bit and scaled by
/// `d * (2 * ((hw >> 12) & 7) + 1)`, so the tile carries the decoded weight and
/// the dot in the main loop stays a plain fma. Decoding here instead of per
/// token is the whole point: one grid lookup serves all [`BM`] tokens.
#[cube]
#[allow(dead_code)]
fn store_row_iq1(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    row: usize,
    row_base: usize,
    step: usize,
    half: usize,
) {
    let base = row_base + (step / 8usize) * IQ1_S_BYTES;
    let chunk = step % 8usize;
    let d = f16_word_at(w, base);
    let hwo = base + 34usize + 2usize * chunk;
    let hw = byte_at(w, hwo) | (byte_at(w, hwo + 1usize) << 8u32);
    // The grid code is `v*8 + dbit`, so the chunk scale carries the /8 the
    // fused kernel folds in through `iq1_code`.
    let dl = d * (2.0f32 * f32::cast_from((hw >> 12u32) & 7u32) + 1.0f32) / 8.0f32;
    let dbit = if (hw & 0x8000u32) != 0u32 {
        -1i32
    } else {
        1i32
    };
    let qwords = word_at(w, base + 2usize + chunk * 4usize);
    #[unroll]
    for h in 0..2usize {
        let l = half * 2usize + h;
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | (((hw >> u32::cast_from(3usize * l)) & 7u32) << 8u32));
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        #[unroll]
        for m in 0..4usize {
            let raw = (lo >> u32::cast_from(m * 8usize)) & 0xFFu32;
            let v = if raw >= 128u32 {
                i32::cast_from(raw) - 256i32
            } else {
                i32::cast_from(raw)
            };
            ws_sm[(half * 16usize + h * 8usize + m) * BN + row] =
                dl * f32::cast_from(v * 8i32 + dbit);
            let raw_hi = (hi >> u32::cast_from(m * 8usize)) & 0xFFu32;
            let vh = if raw_hi >= 128u32 {
                i32::cast_from(raw_hi) - 256i32
            } else {
                i32::cast_from(raw_hi)
            };
            ws_sm[(half * 16usize + h * 8usize + m + 4usize) * BN + row] =
                dl * f32::cast_from(vh * 8i32 + dbit);
        }
    }
}

/// Stage `BM` tokens of one `BK` slice into the shared activation tile, whose
/// `stride` is the number of tokens it holds.
#[cube]
pub(crate) fn load_acts(
    as_sm: &mut Shared<[f32]>,
    y: &[u32],
    ys: &[f32],
    tid: usize,
    t0: usize,
    half: usize,
    k0: usize,
    in_dim: usize,
    m: usize,
    y_base: usize,
    stride: usize,
) {
    let kk0 = tid / stride;
    let tok = tid % stride;
    let t = t0 + tok;
    #[unroll]
    for pass in 0..2usize {
        let kk = kk0 + pass * 16usize;
        let mut v = 0.0f32;
        if t < m {
            let idx = (y_base + t) * in_dim + k0 + kk;
            let byte = idx % 4usize;
            v = q8_f32(word_at(y, idx - byte), byte) * ys[idx / 32usize];
        }
        as_sm[kk * stride + tok] = v;
    }
    let _ = half;
}

#[cube(launch)]
fn matmul_q_lds(
    w: &[u32],
    y: &[u32],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
    block_bytes: usize,
    grid: &[u32],
    w_base: usize,
    out_base: usize,
    y_base: usize,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid % BN;
    let half = tid / BN;
    let out_row = CUBE_POS_X as usize * BN + row;
    if out_row < out_dim {
        let blocks = in_dim / 256usize;
        let steps = in_dim / BK;
        let row_stride = if kind == Q8_0 {
            blocks * 272usize
        } else {
            blocks * block_bytes
        };
        let row_base = out_row * row_stride + w_base;
        let mut as_sm = Shared::<[f32]>::new_slice(BK * BM);
        let mut ws_sm = Shared::<[f32]>::new_slice(BK * BN);
        let mut t0 = 0usize;
        while t0 < m {
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut b0 = 0.0f32;
            let mut b1 = 0.0f32;
            let mut b2 = 0.0f32;
            let mut b3 = 0.0f32;
            let token_base = half * 4usize;
            let has0 = t0 + token_base + 0usize < m;
            let has1 = t0 + token_base + 1usize < m;
            let has2 = t0 + token_base + 2usize < m;
            let has3 = t0 + token_base + 3usize < m;
            let has4 = t0 + token_base + 8usize < m;
            let has5 = t0 + token_base + 9usize < m;
            let has6 = t0 + token_base + 10usize < m;
            let has7 = t0 + token_base + 11usize < m;
            for step in 0..steps {
                let k0 = step * BK;
                load_acts(&mut as_sm, y, ys, tid, t0, half, k0, in_dim, m, y_base, BM);
                if kind == IQ1_S {
                    store_row_iq1(&mut ws_sm, w, grid, row, row_base, step, half);
                } else {
                    store_row(&mut ws_sm, w, row, row_base, step, half, kind, BN);
                }
                sync_cube();
                let use_b = t0 + 8usize < m;
                if use_b {
                    #[unroll]
                    for kk in 0..BK {
                        let wt = ws_sm[kk * BN + row];
                        let ab = kk * BM + token_base;
                        a0 = fma(as_sm[ab], wt, a0);
                        a1 = fma(as_sm[ab + 1usize], wt, a1);
                        a2 = fma(as_sm[ab + 2usize], wt, a2);
                        a3 = fma(as_sm[ab + 3usize], wt, a3);
                        b0 = fma(as_sm[ab + 8usize], wt, b0);
                        b1 = fma(as_sm[ab + 9usize], wt, b1);
                        b2 = fma(as_sm[ab + 10usize], wt, b2);
                        b3 = fma(as_sm[ab + 11usize], wt, b3);
                    }
                } else {
                    #[unroll]
                    for kk in 0..BK {
                        let wt = ws_sm[kk * BN + row];
                        let ab = kk * BM + token_base;
                        a0 = fma(as_sm[ab], wt, a0);
                        a1 = fma(as_sm[ab + 1usize], wt, a1);
                        a2 = fma(as_sm[ab + 2usize], wt, a2);
                        a3 = fma(as_sm[ab + 3usize], wt, a3);
                    }
                }
                sync_cube();
            }
            if has0 {
                out[(out_base + t0 + token_base) * out_dim + row] = a0;
            }
            if has1 {
                out[(out_base + t0 + token_base + 1usize) * out_dim + row] = a1;
            }
            if has2 {
                out[(out_base + t0 + token_base + 2usize) * out_dim + row] = a2;
            }
            if has3 {
                out[(out_base + t0 + token_base + 3usize) * out_dim + row] = a3;
            }
            if has4 {
                out[(out_base + t0 + token_base + 8usize) * out_dim + row] = b0;
            }
            if has5 {
                out[(out_base + t0 + token_base + 9usize) * out_dim + row] = b1;
            }
            if has6 {
                out[(out_base + t0 + token_base + 10usize) * out_dim + row] = b2;
            }
            if has7 {
                out[(out_base + t0 + token_base + 11usize) * out_dim + row] = b3;
            }
            t0 += BM;
        }
    }
}

pub fn launch(
    client: &Client,
    w: &Handle,
    w_words: usize,
    y: &Handle,
    y_len: usize,
    ys: &Handle,
    ys_len: usize,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
    w_base: usize,
    out_base: usize,
    y_base: usize,
) {
    assert!(
        covers(kind, out_dim, in_dim),
        "mm lds shape out={out_dim} in={in_dim} kind={kind}"
    );
    let block_bytes = match kind {
        Q8_0 => 34usize,
        Q4_K => 144usize,
        IQ1_S => IQ1_S_BYTES,
        _ => 176usize,
    };
    // The 1-bit grid is a small constant table; upload it per launch rather than
    // threading a handle through every caller.
    let grid = if kind == IQ1_S {
        let mut words = Vec::with_capacity(4096usize);
        for &v in iq1s_grid.iter() {
            words.push(v as u32);
            words.push((v >> 32) as u32);
        }
        let mut bytes = Vec::with_capacity(words.len() * 4usize);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        client.create_from_slice(&bytes)
    } else {
        client.create_from_slice(&[0u8; 8])
    };
    let grid_len = if kind == IQ1_S { 4096usize } else { 2usize };
    matmul_q_lds::launch(
        client,
        CubeCount::Static((out_dim / BN) as u32, 1, 1),
        CubeDim::new_1d((2 * BN) as u32),
        arg(w, w_words),
        arg(y, y_len),
        arg(ys, ys_len),
        arg(out, out_dim * m),
        out_dim,
        in_dim,
        m,
        kind,
        block_bytes,
        arg(&grid, grid_len),
        w_base,
        out_base,
        y_base,
    );
}
