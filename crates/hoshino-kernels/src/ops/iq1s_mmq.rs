//! IQ1_S MMQ-style matmul for prefill: dequantize weights to shared memory once per BK tile,
//! then reuse across BM=16 tokens. Follows the EQ1 grouped FMA pattern (`eq_group_fma.rs`)
//! but with IQ1_S dequantization (grid LUT lookup + iq1_code).

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::{f16_word_at, word_at};

use crate::ops::arg;

const BM: usize = 16;
const BN: usize = 64;
const BK: usize = 32;
const IQ1_S_BLOCK_BYTES: usize = 50;

pub fn covers(out_dim: usize, in_dim: usize) -> bool {
    out_dim > 0 && out_dim.is_multiple_of(BN) && in_dim > 0 && in_dim.is_multiple_of(BK)
}

/// Launch one workgroup per expert × BN-row tile.
#[allow(clippy::too_many_arguments)]
pub fn launch_all(
    client: &Client,
    w: &Handle,
    w_words: usize,
    grid: &Handle,
    grid_len: usize,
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
    assert!(
        covers(out_dim, in_dim) && n_expert > 0,
        "iq1s mmq shape out={out_dim} in={in_dim} experts={n_expert}"
    );
    iq1s_group_mmq::launch(
        client,
        CubeCount::Static((out_dim / BN) as u32, n_expert as u32, 1),
        CubeDim::new_1d(256),
        arg(w, w_words),
        arg(grid, grid_len),
        arg(x, x_len),
        arg(pairs, pairs_len),
        arg(starts, starts_len),
        arg(out, m_pairs * out_dim),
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

#[cube]
fn iq1s_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
    block_bytes: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let sub = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * block_bytes;
    let d = f16_word_at(w, base);
    let hw = word_at(w, base + 34usize + 2usize * sub) & 0xFFFFu32;
    let dl = d * (2.0f32 * f32::cast_from((hw >> 12u32) & 7u32) + 1.0f32);
    let dbit = if (hw & 0x8000u32) != 0u32 { -1i32 } else { 1i32 };
    let qwords = word_at(w, base + 2usize + sub * 4usize);
    // Each thread handles one qword (8 values) within the sub-block.
    // With 256 threads and BN=64, we have 4 threads per row, each handling one qword.
    let q = li / BN;
    if q < 4usize {
        let qb = (qwords >> u32::cast_from(q * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | (((hw >> u32::cast_from(3usize * q)) & 7u32) << 8u32));
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        // Extract 8 bytes from lo and hi, convert each with iq1_code, store as f32.
        #[unroll]
        for b in 0..4usize {
            let byte_lo = (lo >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let byte_hi = (hi >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let code_lo = {
                let v = if byte_lo >= 128u32 { i32::cast_from(byte_lo) - 256i32 } else { i32::cast_from(byte_lo) };
                v * 8i32 + dbit
            };
            let code_hi = {
                let v = if byte_hi >= 128u32 { i32::cast_from(byte_hi) - 256i32 } else { i32::cast_from(byte_hi) };
                v * 8i32 + dbit
            };
            let k_idx = q * 8usize + b;
            ws_sm[k_idx * BN + col] = f32::cast_from(code_lo) * dl * 0.125f32;
            ws_sm[(k_idx + 4usize) * BN + col] = f32::cast_from(code_hi) * dl * 0.125f32;
        }
    }
}

#[cube]
fn iq1s_load_acts(
    x: &[f32],
    pairs: &[u32],
    pair_start: usize,
    t0: usize,
    n_tokens: usize,
    k0: usize,
    in_dim: usize,
    by_pair: u32,
    n_used: usize,
    as_sm: &mut Shared<[f32]>,
) {
    let li = UNIT_POS_X as usize;
    let kk0 = li / BM;
    let tok = li % BM;
    let t = t0 + tok;
    let mut row = 0usize;
    if t < n_tokens {
        let p = usize::cast_from(pairs[pair_start + t]);
        row = if by_pair == 0u32 { p / n_used } else { p };
    }
    #[unroll]
    for pass in 0..2usize {
        let kk = kk0 + pass * 16usize;
        let mut v = 0.0f32;
        if t < n_tokens {
            v = x[row * in_dim + k0 + kk];
        }
        as_sm[kk * BM + tok] = v;
    }
}

#[cube(launch)]
fn iq1s_group_mmq(
    w: &[u32],
    grid: &[u32],
    x: &[f32],
    pairs: &[u32],
    starts: &[u32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_expert: usize,
    slice_bytes: usize,
    w_base0: usize,
    m_pairs: usize,
    by_pair: u32,
    n_used: usize,
) {
    let e = CUBE_POS_Y as usize;
    if e < n_expert {
        let wg_col = CUBE_POS_X as usize * BN;
        let p_start = usize::cast_from(starts[e]);
        let p_end = usize::cast_from(starts[e + 1usize]);
        let n_tokens = p_end - p_start;
        if n_tokens > 0usize {
            let li = UNIT_POS_X as usize;
            let row = li % BN;
            let tok_group = li / BN;
            let out_row = wg_col + row;
            let w_base = w_base0 + e * slice_bytes;
            let steps = in_dim / BK;
            let mut as_sm = Shared::<[f32]>::new_slice(BK * BM);
            let mut ws_sm = Shared::<[f32]>::new_slice(BK * BN);
            let mut t0 = 0usize;
            while t0 < n_tokens {
                let mut acc = [0.0f32; 4];
                let token_base = tok_group * 4usize;
                for step in 0..steps {
                    let k0 = step * BK;
                    iq1s_load_acts(x, pairs, p_start, t0, n_tokens, k0, in_dim, by_pair, n_used, &mut as_sm);
                    iq1s_dequant_row(&mut ws_sm, w, grid, row, w_base, k0, in_dim, IQ1_S_BLOCK_BYTES);
                    sync_cube();
                    for kk in 0..BK {
                        let wt = ws_sm[kk * BN + row];
                        let act_base = kk * BM + token_base;
                        acc[0] = fma(as_sm[act_base], wt, acc[0]);
                        acc[1] = fma(as_sm[act_base + 1usize], wt, acc[1]);
                        acc[2] = fma(as_sm[act_base + 2usize], wt, acc[2]);
                        acc[3] = fma(as_sm[act_base + 3usize], wt, acc[3]);
                    }
                    sync_cube();
                }
                if out_row < out_dim {
                    for ti in 0..4usize {
                        let t = t0 + token_base + ti;
                        if t < n_tokens {
                            let p = usize::cast_from(pairs[p_start + t]);
                            out[p * out_dim + out_row] = acc[ti];
                        }
                    }
                }
                t0 += BM;
            }
        }
    }
    let _ = m_pairs;
}
