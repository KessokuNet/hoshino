//! All-experts prefill GEMM for EQ1 routed weights on gfx803.
//!
//! One launch covers every expert of a projection: a workgroup owns one
//! expert and a 128-row output tile, loops over the expert's token pairs in
//! tiles of 16, stages the dequantized weight tile in shared memory and
//! accumulates with f32 FMAs. The dense EQ-FMA kernel's trellis unpack is
//! reused for four rows at a time, so each weight is unpacked once per
//! 16-token tile instead of once per 4-token tile, and the whole launch sees
//! all experts at once instead of a stream of tiny per-expert grids.

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::word_at;

use crate::ops::arg;

const BM: usize = 16;
const BN: usize = 128;
const BK: usize = 32;

pub fn covers(out_dim: usize, in_dim: usize) -> bool {
    out_dim > 0 && out_dim.is_multiple_of(BN) && in_dim > 0 && in_dim.is_multiple_of(BK)
}

pub fn launch_all(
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
    assert!(
        covers(out_dim, in_dim) && n_expert > 0,
        "eq1 grouped fma shape out={out_dim} in={in_dim} experts={n_expert}"
    );
    let tab = crate::ops::eq_tab(client);
    eq1_group_fma::launch(
        client,
        CubeCount::Static((out_dim / BN) as u32, n_expert as u32, 1),
        CubeDim::new_1d(256),
        arg(w, w_words),
        arg(&tab, 512),
        arg(scale, scale_len),
        scale_len,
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
fn eq_scale(byte: u32) -> f32 {
    let b = byte & 0x7fu32;
    let e = (b >> 3u32) & 0xfu32;
    let m = b & 7u32;
    if e == 0u32 {
        f32::cast_from(m) * (1.0f32 / 512.0f32)
    } else {
        f32::from_bits(((120u32 + e) << 23u32) | (m << 20u32))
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

#[cube]
fn signed_byte(b: u32) -> i32 {
    let v = i32::cast_from(b);
    let sign = i32::cast_from((b >> 7u32) & 1u32);
    v - sign * 256i32
}

#[cube]
fn eq1_store_group(
    tab: &[u32],
    ws_sm: &mut Shared<[f32]>,
    row: usize,
    qidx: usize,
    wg: u32,
    carry: u32,
    sc: f32,
) {
    let shift = 28usize - 4usize * qidx;
    let raw = if qidx >= 3usize {
        (wg >> u32::cast_from(shift)) & 0x3fffu32
    } else {
        let low = wg >> u32::cast_from(shift);
        let high = carry << u32::cast_from(32usize - shift);
        (low | high) & 0x3fffu32
    };
    let sgn = raw >> 10u32;
    let lo = raw & 0x3ffu32;
    let h = (lo * 0x9e37_79b1u32) >> 21u32;
    let perm = (h >> 9u32) & 3u32;
    let idx = (h & 511u32) as usize;
    let word = tab[idx];
    let b0 = (word >> u32::cast_from(8usize * (0usize ^ (perm as usize)))) & 0xFFu32;
    let b1 = (word >> u32::cast_from(8usize * (1usize ^ (perm as usize)))) & 0xFFu32;
    let b2 = (word >> u32::cast_from(8usize * (2usize ^ (perm as usize)))) & 0xFFu32;
    let b3 = (word >> u32::cast_from(8usize * (3usize ^ (perm as usize)))) & 0xFFu32;
    let s0 = 1i32 - 2i32 * i32::cast_from((sgn >> 0u32) & 1u32);
    let s1 = 1i32 - 2i32 * i32::cast_from((sgn >> 1u32) & 1u32);
    let s2 = 1i32 - 2i32 * i32::cast_from((sgn >> 2u32) & 1u32);
    let s3 = 1i32 - 2i32 * i32::cast_from((sgn >> 3u32) & 1u32);
    let k0 = qidx * 4usize;
    ws_sm[(k0 + 0usize) * BN + row] = f32::cast_from(signed_byte(b0) * s0) * sc;
    ws_sm[(k0 + 1usize) * BN + row] = f32::cast_from(signed_byte(b1) * s1) * sc;
    ws_sm[(k0 + 2usize) * BN + row] = f32::cast_from(signed_byte(b2) * s2) * sc;
    ws_sm[(k0 + 3usize) * BN + row] = f32::cast_from(signed_byte(b3) * s3) * sc;
}

#[cube]
fn store_w(
    ws_sm: &mut Shared<[f32]>,
    w: &[u32],
    tab: &[u32],
    row: usize,
    w_base: usize,
    wg_col: usize,
    k0: usize,
    in_dim: usize,
    rscale: f32,
) {
    let li = UNIT_POS_X as usize;
    let col = li % BN;
    let half = li / BN;
    let out_row = wg_col + col;
    let nb = in_dim / 256usize;
    let step = k0 / BK;
    let block = step / 8usize;
    let si = step % 8usize;
    let base = w_base + (out_row * nb + block) * 35usize;
    let header = word_at(w, base);
    let init = word_at(w, base + 1usize) & 0x3ffu32;
    let wg = word_at(w, base + 3usize + si * 4usize);
    let carry = if si == 0usize {
        init
    } else {
        word_at(w, base + 3usize + (si - 1usize) * 4usize) & 0x3ffu32
    };
    let sc = eq_scale(header & 0xFFu32) * rscale;
    let qbase = half * 4usize;
    #[unroll]
    for q in 0..4usize {
        eq1_store_group(tab, ws_sm, row, qbase + q, wg, carry, sc);
    }
}

#[cube]
fn load_acts(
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
fn eq1_group_fma(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_len: usize,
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
            let scale_base1 = if scale_len == 0usize {
                0usize
            } else {
                e * out_dim + 1usize
            };
            let rscale = eq_row_scale(scale, scale_base1, out_row);
            let steps = in_dim / BK;
            let mut as_sm = Shared::<[f32]>::new_slice(BK * BM);
            let mut ws_sm = Shared::<[f32]>::new_slice(BK * BN);
            let mut t0 = 0usize;
            while t0 < n_tokens {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut b0 = 0.0f32;
                let mut b1 = 0.0f32;
                let mut b2 = 0.0f32;
                let mut b3 = 0.0f32;
                let token_base = tok_group * 4usize;
                let has0 = t0 + token_base + 0usize < n_tokens;
                let has1 = t0 + token_base + 1usize < n_tokens;
                let has2 = t0 + token_base + 2usize < n_tokens;
                let has3 = t0 + token_base + 3usize < n_tokens;
                let has4 = t0 + token_base + 8usize < n_tokens;
                let has5 = t0 + token_base + 9usize < n_tokens;
                let has6 = t0 + token_base + 10usize < n_tokens;
                let has7 = t0 + token_base + 11usize < n_tokens;
                for step in 0..steps {
                    let k0 = step * BK;
                    load_acts(
                        x, pairs, p_start, t0, n_tokens, k0, in_dim, by_pair, n_used, &mut as_sm,
                    );
                    store_w(&mut ws_sm, w, tab, row, w_base, wg_col, k0, in_dim, rscale);
                    sync_cube();
                    let use_b = t0 + 8usize < n_tokens;
                    if use_b {
                        #[unroll]
                        for kk in 0..BK {
                            let wt = ws_sm[kk * BN + row];
                            let act_base = kk * BM + token_base;
                            a0 = fma(as_sm[act_base], wt, a0);
                            a1 = fma(as_sm[act_base + 1usize], wt, a1);
                            a2 = fma(as_sm[act_base + 2usize], wt, a2);
                            a3 = fma(as_sm[act_base + 3usize], wt, a3);
                            b0 = fma(as_sm[act_base + 8usize], wt, b0);
                            b1 = fma(as_sm[act_base + 9usize], wt, b1);
                            b2 = fma(as_sm[act_base + 10usize], wt, b2);
                            b3 = fma(as_sm[act_base + 11usize], wt, b3);
                        }
                    } else {
                        #[unroll]
                        for kk in 0..BK {
                            let wt = ws_sm[kk * BN + row];
                            let act_base = kk * BM + token_base;
                            a0 = fma(as_sm[act_base], wt, a0);
                            a1 = fma(as_sm[act_base + 1usize], wt, a1);
                            a2 = fma(as_sm[act_base + 2usize], wt, a2);
                            a3 = fma(as_sm[act_base + 3usize], wt, a3);
                        }
                    }
                    sync_cube();
                }
                if out_row < out_dim {
                    if has0 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base]);
                        out[p * out_dim + out_row] = a0;
                    }
                    if has1 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 1usize]);
                        out[p * out_dim + out_row] = a1;
                    }
                    if has2 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 2usize]);
                        out[p * out_dim + out_row] = a2;
                    }
                    if has3 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 3usize]);
                        out[p * out_dim + out_row] = a3;
                    }
                    if has4 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 8usize]);
                        out[p * out_dim + out_row] = b0;
                    }
                    if has5 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 9usize]);
                        out[p * out_dim + out_row] = b1;
                    }
                    if has6 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 10usize]);
                        out[p * out_dim + out_row] = b2;
                    }
                    if has7 {
                        let p = usize::cast_from(pairs[p_start + t0 + token_base + 11usize]);
                        out[p * out_dim + out_row] = b3;
                    }
                }
                t0 += BM;
            }
        }
    }
    let _ = m_pairs;
}
