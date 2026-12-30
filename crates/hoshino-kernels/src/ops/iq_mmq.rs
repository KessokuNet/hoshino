//! Generalized IQ MMQ-style matmul for prefill: dequantize weights to shared memory once per BK tile,
//! then reuse across BM=16 tokens. Supports IQ2_XXS (16), IQ2_XS (17), IQ1_S (19), IQ2_S (22), IQ1_M (29).

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::{f16_bits_to_f32, f16_word_at, word_at};

use crate::ops::arg;

const BM: usize = 16;
const BN: usize = 64;
const BK: usize = 32;

pub fn covers(out_dim: usize, in_dim: usize) -> bool {
    out_dim > 0 && out_dim.is_multiple_of(BN) && in_dim > 0 && in_dim.is_multiple_of(BK)
}

pub fn block_bytes(kind: u32) -> usize {
    match kind {
        16 => 66, // IQ2_XXS
        17 => 74, // IQ2_XS
        19 => 50, // IQ1_S
        22 => 82, // IQ2_S
        29 => 56, // IQ1_M
        _ => 0,
    }
}

/// Launch one workgroup per expert × BN-row tile.
#[allow(clippy::too_many_arguments)]
pub fn launch_all(
    client: &Client,
    kind: u32,
    w: &Handle,
    w_words: usize,
    grid: &Handle,
    grid_len: usize,
    signs: &Handle,
    signs_len: usize,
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
    let bb = block_bytes(kind);
    assert!(
        covers(out_dim, in_dim) && n_expert > 0 && bb > 0,
        "iq mmq shape out={out_dim} in={in_dim} experts={n_expert} kind={kind}"
    );
    iq_group_mmq::launch(
        client,
        CubeCount::Static((out_dim / BN) as u32, n_expert as u32, 1),
        CubeDim::new_1d(256),
        arg(w, w_words),
        arg(grid, grid_len),
        arg(signs, signs_len),
        arg(x, x_len),
        arg(pairs, pairs_len),
        arg(starts, starts_len),
        arg(out, m_pairs * out_dim),
        kind,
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

// ---- IQ1_S dequant (kind 19) ----

#[cube]
fn iq1s_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let sub = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * 50usize;
    let d = f16_word_at(w, base);
    let hw = word_at(w, base + 34usize + 2usize * sub) & 0xFFFFu32;
    let dl = d * (2.0f32 * f32::cast_from((hw >> 12u32) & 7u32) + 1.0f32);
    let dbit = if (hw & 0x8000u32) != 0u32 { -1i32 } else { 1i32 };
    let qwords = word_at(w, base + 2usize + sub * 4usize);
    let q = li / BN;
    if q < 4usize {
        let qb = (qwords >> u32::cast_from(q * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | (((hw >> u32::cast_from(3usize * q)) & 7u32) << 8u32));
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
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

// ---- IQ1_M dequant (kind 29) ----

#[cube]
fn iq1m_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let chunk = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * 56usize;

    let s0 = word_at(w, base + 48usize);
    let s1 = word_at(w, base + 52usize);
    let sc0 = s0 & 0xFFFFu32;
    let sc1 = s0 >> 16u32;
    let sc2 = s1 & 0xFFFFu32;
    let sc3 = s1 >> 16u32;
    let d_bits = (sc0 >> 12u32)
        | ((sc1 >> 8u32) & 0x00F0u32)
        | ((sc2 >> 4u32) & 0x0F00u32)
        | (sc3 & 0xF000u32);
    let d = f16_bits_to_f32(d_bits);

    let sc = if chunk < 2usize { sc0 } else if chunk < 4usize { sc1 } else if chunk < 6usize { sc2 } else { sc3 };
    let sh = if chunk % 2usize == 0usize { 0u32 } else { 6u32 };
    let dl1 = d * (2.0f32 * f32::cast_from((sc >> sh) & 7u32) + 1.0f32);
    let dl2 = d * (2.0f32 * f32::cast_from((sc >> (sh + 3u32)) & 7u32) + 1.0f32);
    let m0 = dl1 * 0.125f32;
    let m2 = dl2 * 0.125f32;

    let qw = word_at(w, base + chunk * 4usize);
    let qh = word_at(w, base + 32usize + chunk * 2usize);
    let h0 = qh & 0xFFu32;
    let h1 = (qh >> 8u32) & 0xFFu32;

    let idx0 = usize::cast_from((qw & 0xFFu32) | ((h0 << 8u32) & 0x700u32));
    let idx1 = usize::cast_from(((qw >> 8u32) & 0xFFu32) | ((h0 << 4u32) & 0x700u32));
    let idx2 = usize::cast_from(((qw >> 16u32) & 0xFFu32) | ((h1 << 8u32) & 0x700u32));
    let idx3 = usize::cast_from((qw >> 24u32) | ((h1 << 4u32) & 0x700u32));

    let n0 = if (h0 & 0x08u32) != 0u32 { -1i32 } else { 1i32 };
    let n1 = if (h0 & 0x80u32) != 0u32 { -1i32 } else { 1i32 };
    let n2 = if (h1 & 0x08u32) != 0u32 { -1i32 } else { 1i32 };
    let n3 = if (h1 & 0x80u32) != 0u32 { -1i32 } else { 1i32 };

    let q = li / BN;
    if q < 4usize {
        // Select idx, n, m based on q (0..3) without match on usize.
        let idx = if q == 0usize { idx0 }
            else if q == 1usize { idx1 }
            else if q == 2usize { idx2 }
            else { idx3 };
        let n = if q == 0usize { n0 }
            else if q == 1usize { n1 }
            else if q == 2usize { n2 }
            else { n3 };
        let m = if q < 2usize { m0 } else { m2 };
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        #[unroll]
        for b in 0..4usize {
            let byte_lo = (lo >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let byte_hi = (hi >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let code_lo = {
                let v = if byte_lo >= 128u32 { i32::cast_from(byte_lo) - 256i32 } else { i32::cast_from(byte_lo) };
                v * 8i32 + n
            };
            let code_hi = {
                let v = if byte_hi >= 128u32 { i32::cast_from(byte_hi) - 256i32 } else { i32::cast_from(byte_hi) };
                v * 8i32 + n
            };
            let k_idx = q * 8usize + b;
            ws_sm[k_idx * BN + col] = f32::cast_from(code_lo) * m;
            ws_sm[(k_idx + 4usize) * BN + col] = f32::cast_from(code_hi) * m;
        }
    }
}

// ---- IQ2_XXS dequant (kind 16) ----

#[cube]
fn iq2xxs_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    signs: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let chunk = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * 66usize;

    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let a0 = word_at(w, qs + chunk * 8usize);
    let a1 = word_at(w, qs + chunk * 8usize + 4usize);
    let db = d * (0.5f32 + f32::cast_from(a1 >> 28u32)) * 0.25f32;

    let q = li / BN;
    if q < 4usize {
        let l = q;
        let idx = usize::cast_from((a0 >> u32::cast_from(l * 8usize)) & 0xFFu32);
        let si = usize::cast_from((a1 >> u32::cast_from(l * 7usize)) & 127u32);
        let s_val = signs[si];
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        #[unroll]
        for b in 0..4usize {
            let byte_lo = (lo >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let byte_hi = (hi >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let sgn_lo = if ((s_val >> u32::cast_from(b)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let sgn_hi = if ((s_val >> u32::cast_from(b + 4usize)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let k_idx = q * 8usize + b;
            ws_sm[k_idx * BN + col] = f32::cast_from(byte_lo) * sgn_lo * db;
            ws_sm[(k_idx + 4usize) * BN + col] = f32::cast_from(byte_hi) * sgn_hi * db;
        }
    }
}

// ---- IQ2_XS dequant (kind 17) ----

#[cube]
fn iq2xs_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    signs: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let chunk = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * 74usize;

    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let sc = word_at(w, base + 66usize + chunk) & 0xFFu32;
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;

    let q = li / BN;
    if q < 4usize {
        let l = q;
        let qq = word_at(w, qs + chunk * 8usize + l * 2usize) & 0xFFFFu32;
        let idx = usize::cast_from(qq & 511u32);
        let si = usize::cast_from((qq >> 9u32) & 127u32);
        let s_val = signs[si];
        let db = if l < 2usize { db0 } else { db1 };
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        #[unroll]
        for b in 0..4usize {
            let byte_lo = (lo >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let byte_hi = (hi >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let sgn_lo = if ((s_val >> u32::cast_from(b)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let sgn_hi = if ((s_val >> u32::cast_from(b + 4usize)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let k_idx = q * 8usize + b;
            ws_sm[k_idx * BN + col] = f32::cast_from(byte_lo) * sgn_lo * db;
            ws_sm[(k_idx + 4usize) * BN + col] = f32::cast_from(byte_hi) * sgn_hi * db;
        }
    }
}

// ---- IQ2_S dequant (kind 22) ----

#[cube]
fn iq2s_dequant_row(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    grid: &[u32],
    row: usize,
    w_base: usize,
    k0: usize,
    in_dim: usize,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let out_row = row + col;
    let nb = in_dim / 256usize;
    let block = k0 / 256usize;
    let chunk = (k0 % 256usize) / 32usize;
    let base = w_base + (out_row * nb + block) * 82usize;

    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let qh = word_at(w, base + 66usize + chunk) & 0xFFu32;
    let sc = word_at(w, base + 74usize + chunk) & 0xFFu32;
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;

    let qwords = word_at(w, qs + chunk * 4usize);
    let swords = word_at(w, base + 34usize + chunk * 4usize);

    let q = li / BN;
    if q < 4usize {
        let l = q;
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | ((qh << u32::cast_from(8usize - 2usize * l)) & 0x300u32));
        let s = (swords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let db = if l < 2usize { db0 } else { db1 };
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        #[unroll]
        for b in 0..4usize {
            let byte_lo = (lo >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let byte_hi = (hi >> u32::cast_from(b * 8usize)) & 0xFFu32;
            let sgn_lo = if ((s >> u32::cast_from(b)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let sgn_hi = if ((s >> u32::cast_from(b + 4usize)) & 1u32) != 0u32 { -1.0f32 } else { 1.0f32 };
            let k_idx = q * 8usize + b;
            ws_sm[k_idx * BN + col] = f32::cast_from(byte_lo) * sgn_lo * db;
            ws_sm[(k_idx + 4usize) * BN + col] = f32::cast_from(byte_hi) * sgn_hi * db;
        }
    }
}

// ---- Shared activation loading ----

#[cube]
fn iq_load_acts(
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

// ---- Main kernel ----

#[cube(launch)]
fn iq_group_mmq(
    w: &[u32],
    grid: &[u32],
    signs: &[u32],
    x: &[f32],
    pairs: &[u32],
    starts: &[u32],
    out: &mut [f32],
    kind: u32,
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
                    iq_load_acts(x, pairs, p_start, t0, n_tokens, k0, in_dim, by_pair, n_used, &mut as_sm);

                    // Dispatch dequant based on kind
                    if kind == 19u32 {
                        iq1s_dequant_row(&mut ws_sm, w, grid, row, w_base, k0, in_dim);
                    } else if kind == 29u32 {
                        iq1m_dequant_row(&mut ws_sm, w, grid, row, w_base, k0, in_dim);
                    } else if kind == 16u32 {
                        iq2xxs_dequant_row(&mut ws_sm, w, grid, signs, row, w_base, k0, in_dim);
                    } else if kind == 17u32 {
                        iq2xs_dequant_row(&mut ws_sm, w, grid, signs, row, w_base, k0, in_dim);
                    } else if kind == 22u32 {
                        iq2s_dequant_row(&mut ws_sm, w, grid, row, w_base, k0, in_dim);
                    }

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