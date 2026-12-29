//! Prefill GEMM for the Elastic trellis formats on gfx803.
//!
//! Same 128×128 tile as `kq_fma`: one workgroup stages a 32-wide K slice of
//! the weight tile and the activation tile into shared memory, and every
//! thread FMAs an 8×8 register block. The trellis weights are unpacked once
//! per weight tile instead of once per four-token tile, which is what made
//! the EQ4 dense projections decode-bound.

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::word_at;

use crate::ops::arg;

const BM: usize = 128;
const BN: usize = 128;
const BK: usize = 32;

/// `true` when the tile grid covers the shape exactly. Ragged N or a K that
/// is not a whole number of 256-element EQ blocks stays on the token-tile
/// matmul.
pub fn covers(out_dim: usize, in_dim: usize) -> bool {
    out_dim > 0 && out_dim.is_multiple_of(BN) && in_dim > 0 && in_dim.is_multiple_of(256)
}

pub fn launch(
    client: &Client,
    w: &Handle,
    tab: &Handle,
    scale: &Handle,
    scale_len: usize,
    scale_base1: usize,
    a: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
) {
    assert!(
        covers(out_dim, in_dim) && m > 0,
        "eq_fma shape out={out_dim} in={in_dim} m={m}"
    );
    let tiles_n = (out_dim / BN) as u32;
    let tiles_m = m.div_ceil(BM) as u32;
    let splits = split_count(m, in_dim, out_dim);
    let dst = if splits == 1 {
        out.clone()
    } else {
        client.empty(splits * m * out_dim * 4)
    };
    eq_fma::launch(
        client,
        CubeCount::Static(tiles_n, tiles_m, splits as u32),
        CubeDim::new_1d(256),
        arg(w, 1),
        arg(tab, 512),
        arg(scale, scale_len),
        scale_base1,
        arg(a, m * in_dim),
        arg(&dst, splits * m * out_dim),
        out_dim,
        in_dim,
        m,
        splits,
        kind,
    );
    if splits > 1 {
        let n = m * out_dim;
        let blocks = n.div_ceil(256).max(1);
        let gx = blocks.min(65535);
        splitk_reduce::launch(
            client,
            CubeCount::Static(gx as u32, blocks.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(256),
            arg(&dst, splits * n),
            arg(out, n),
            n,
            splits,
        );
    }
}

fn split_count(m: usize, in_dim: usize, out_dim: usize) -> usize {
    const TARGET_GROUPS: usize = 36 * 8;
    const MAX_SPLITS: usize = 8;
    let grid = m.div_ceil(BM) * (out_dim / BN).max(1);
    let mut splits = TARGET_GROUPS
        .div_ceil(grid.max(1))
        .next_power_of_two()
        .clamp(1, MAX_SPLITS);
    while splits > 1 && !in_dim.is_multiple_of(256 * splits) {
        splits /= 2;
    }
    splits
}

#[cube]
fn eq_scale(byte: u32) -> f32 {
    let b = byte & 0x7fu32;
    let e = (b >> 3u32) & 0xfu32;
    let m = f32::cast_from(b & 7u32);
    if e == 0u32 {
        let mut s = 1.0f32;
        let mut t = 9i32;
        while t > 0i32 {
            s *= 0.5f32;
            t -= 1i32;
        }
        m * s
    } else {
        let mut s = 1.0f32;
        let mut ee = i32::cast_from(e) - 10i32;
        while ee > 0i32 {
            s *= 2.0f32;
            ee -= 1i32;
        }
        while ee < 0i32 {
            s *= 0.5f32;
            ee += 1i32;
        }
        (8.0f32 + m) * s
    }
}

#[cube]
fn eq_base_byte(tab: &[u32], i: usize) -> i32 {
    let word = tab[i / 4usize];
    let v = (word >> u32::cast_from((i % 4usize) * 8usize)) & 0xFFu32;
    if v >= 128u32 {
        i32::cast_from(v) - 256i32
    } else {
        i32::cast_from(v)
    }
}

#[cube]
fn eq_signed(v: i32, sgn: u32, jj: u32) -> i32 {
    if ((sgn >> jj) & 1u32) != 0u32 { -v } else { v }
}

#[cube]
fn eq_row_scale(scale: &[f32], scale_base1: usize, row: usize) -> f32 {
    if scale_base1 == 0usize {
        1.0f32
    } else {
        scale[scale_base1 - 1usize + row]
    }
}

/// Four consecutive weights of one row, dequantized to f32 with the block
/// scale and companion row scale applied. `e0` is a multiple of 4, so the
/// four weights are the four trellis outputs of one hash step in one plane
/// slice.
#[cube]
fn eq_four(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    row: usize,
    e0: usize,
    in_dim: usize,
    #[comptime] kind: u32,
) -> Vector<f32, Const<4>> {
    let planes = if comptime!(kind == 10101u32) {
        1usize
    } else if comptime!(kind == 10102u32 || kind == 10106u32) {
        2usize
    } else if comptime!(kind == 10103u32) {
        3usize
    } else {
        4usize
    };
    let residual = comptime!(kind == 10106u32 || kind == 10108u32);
    let init_bytes = (10usize * planes).div_ceil(8usize);
    let extra = if comptime!(residual) {
        129usize
    } else {
        0usize
    };
    let block_bytes = 1usize + init_bytes + 32usize * planes + extra;
    let nb = in_dim / 256usize;
    let block = e0 / 256usize;
    let eb = e0 % 256usize;
    let base = (row * nb + block) * block_bytes;
    let si = eb / 32usize;
    let eb32 = eb % 32usize;
    let qidx = eb32 / 4usize;
    let shift = 28usize - 4usize * qidx;
    let mut a0 = 0i32;
    let mut a1 = 0i32;
    let mut a2 = 0i32;
    let mut a3 = 0i32;
    for k in 0..planes {
        let bit = 10usize * k;
        let fword = word_at(w, base + 1usize + bit / 8usize);
        let init_plane = (fword >> u32::cast_from(bit % 8usize)) & 0x3ffu32;
        let plane = base + 1usize + init_bytes + 32usize * k;
        let wg = word_at(w, plane + si * 4usize);
        let carry = if si == 0usize {
            init_plane
        } else {
            word_at(w, plane + (si - 1usize) * 4usize) & 0x3ffu32
        };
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
        let ti = idx * 4usize;
        let v0 = eq_base_byte(tab, ti + (0usize ^ (perm as usize)));
        let v1 = eq_base_byte(tab, ti + (1usize ^ (perm as usize)));
        let v2 = eq_base_byte(tab, ti + (2usize ^ (perm as usize)));
        let v3 = eq_base_byte(tab, ti + (3usize ^ (perm as usize)));
        a0 = a0 * 2i32 + eq_signed(v0, sgn, 0u32);
        a1 = a1 * 2i32 + eq_signed(v1, sgn, 1u32);
        a2 = a2 * 2i32 + eq_signed(v2, sgn, 2u32);
        a3 = a3 * 2i32 + eq_signed(v3, sgn, 3u32);
    }
    let mut t0 = f32::cast_from(a0);
    let mut t1 = f32::cast_from(a1);
    let mut t2 = f32::cast_from(a2);
    let mut t3 = f32::cast_from(a3);
    if comptime!(residual) {
        let at = 1usize + init_bytes + 32usize * planes;
        let rel = eq_scale(word_at(w, base + at) & 0xFFu32) * 0.0625f32;
        let rb = base + at + 1usize + eb / 2usize;
        let word = word_at(w, rb);
        let byte0 = word & 0xFFu32;
        let byte1 = (word >> 8u32) & 0xFFu32;
        let n0 = byte0 & 0xFu32;
        let n1 = byte0 >> 4u32;
        let n2 = byte1 & 0xFu32;
        let n3 = byte1 >> 4u32;
        t0 += rel * f32::cast_from(2i32 * i32::cast_from(n0) - 15i32);
        t1 += rel * f32::cast_from(2i32 * i32::cast_from(n1) - 15i32);
        t2 += rel * f32::cast_from(2i32 * i32::cast_from(n2) - 15i32);
        t3 += rel * f32::cast_from(2i32 * i32::cast_from(n3) - 15i32);
    }
    let sc = eq_scale(word_at(w, base) & 0xFFu32) * eq_row_scale(scale, scale_base1, row);
    let mut out = Vector::<f32, Const<4>>::broadcast(0.0f32);
    out.insert(0usize, t0 * sc);
    out.insert(1usize, t1 * sc);
    out.insert(2usize, t2 * sc);
    out.insert(3usize, t3 * sc);
    out
}

#[cube]
fn store_acts(
    a: &[Vector<f32, Const<4>>],
    as_sm: &mut Shared<[Vector<f32, Const<4>>]>,
    li: usize,
    wg_row: usize,
    k0: usize,
    in_dim: usize,
    m: usize,
) {
    let row4 = li % 32usize;
    let kbase = (li / 32usize) * 4usize;
    let row0 = wg_row + row4 * 4usize;
    let mut r0 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut r1 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut r2 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut r3 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let k = k0 + kbase;
    if row0 < m {
        r0 = a[(row0 * in_dim + k) / 4usize];
    }
    if row0 + 1usize < m {
        r1 = a[((row0 + 1usize) * in_dim + k) / 4usize];
    }
    if row0 + 2usize < m {
        r2 = a[((row0 + 2usize) * in_dim + k) / 4usize];
    }
    if row0 + 3usize < m {
        r3 = a[((row0 + 3usize) * in_dim + k) / 4usize];
    }
    #[unroll]
    for t in 0..4usize {
        let mut v = Vector::<f32, Const<4>>::broadcast(0.0f32);
        v.insert(0usize, r0.extract(t));
        v.insert(1usize, r1.extract(t));
        v.insert(2usize, r2.extract(t));
        v.insert(3usize, r3.extract(t));
        as_sm[(kbase + t) * 32usize + row4] = v;
    }
}

#[cube]
fn store_w(
    ws: &mut Shared<[Vector<f32, Const<4>>]>,
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    k0: usize,
    wg_col: usize,
    in_dim: usize,
    #[comptime] kind: u32,
) {
    let li = UNIT_POS_X as usize;
    let col4 = li % 32usize;
    let kbase = (li / 32usize) * 4usize;
    let col0 = wg_col + col4 * 4usize;
    let e0 = k0 + kbase;
    let c0 = eq_four(w, tab, scale, scale_base1, col0, e0, in_dim, kind);
    let c1 = eq_four(w, tab, scale, scale_base1, col0 + 1usize, e0, in_dim, kind);
    let c2 = eq_four(w, tab, scale, scale_base1, col0 + 2usize, e0, in_dim, kind);
    let c3 = eq_four(w, tab, scale, scale_base1, col0 + 3usize, e0, in_dim, kind);
    #[unroll]
    for t in 0..4usize {
        let mut v = Vector::<f32, Const<4>>::broadcast(0.0f32);
        v.insert(0usize, c0.extract(t));
        v.insert(1usize, c1.extract(t));
        v.insert(2usize, c2.extract(t));
        v.insert(3usize, c3.extract(t));
        ws[(kbase + t) * 32usize + col4] = v;
    }
}

#[cube(launch)]
fn eq_fma(
    w: &[u32],
    tab: &[u32],
    scale: &[f32],
    scale_base1: usize,
    a: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    splits: usize,
    #[comptime] kind: u32,
) {
    let li = UNIT_POS_X as usize;
    let tr = li % 16usize;
    let tc = li / 16usize;
    let wg_row = CUBE_POS_Y as usize * BM;
    let wg_col = CUBE_POS_X as usize * BN;
    let slice = CUBE_POS_Z as usize;
    let k_slice = in_dim / splits;
    let k0b = slice * k_slice;

    let mut as_sm = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    let mut ws = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);

    let mut acc0 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc1 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc2 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc3 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc4 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc5 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc6 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc7 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc8 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc9 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc10 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc11 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc12 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc13 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc14 = Vector::<f32, Const<4>>::broadcast(0.0f32);
    let mut acc15 = Vector::<f32, Const<4>>::broadcast(0.0f32);

    let steps = k_slice / BK;
    store_acts(a, &mut as_sm, li, wg_row, k0b, in_dim, m);
    store_w(
        &mut ws,
        w,
        tab,
        scale,
        scale_base1,
        k0b,
        wg_col,
        in_dim,
        kind,
    );
    sync_cube();

    for step in 0..steps {
        #[unroll]
        for kk in 0..BK {
            let a0 = as_sm[kk * 32usize + tr];
            let a1 = as_sm[kk * 32usize + 16usize + tr];
            let b0 = ws[kk * 32usize + tc];
            let b1 = ws[kk * 32usize + 16usize + tc];
            acc0 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(0usize)),
                b0,
                acc0,
            );
            acc1 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(1usize)),
                b0,
                acc1,
            );
            acc2 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(2usize)),
                b0,
                acc2,
            );
            acc3 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(3usize)),
                b0,
                acc3,
            );
            acc4 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(0usize)),
                b0,
                acc4,
            );
            acc5 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(1usize)),
                b0,
                acc5,
            );
            acc6 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(2usize)),
                b0,
                acc6,
            );
            acc7 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(3usize)),
                b0,
                acc7,
            );
            acc8 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(0usize)),
                b1,
                acc8,
            );
            acc9 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(1usize)),
                b1,
                acc9,
            );
            acc10 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(2usize)),
                b1,
                acc10,
            );
            acc11 = fma(
                Vector::<f32, Const<4>>::broadcast(a0.extract(3usize)),
                b1,
                acc11,
            );
            acc12 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(0usize)),
                b1,
                acc12,
            );
            acc13 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(1usize)),
                b1,
                acc13,
            );
            acc14 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(2usize)),
                b1,
                acc14,
            );
            acc15 = fma(
                Vector::<f32, Const<4>>::broadcast(a1.extract(3usize)),
                b1,
                acc15,
            );
        }
        if step + 1usize < steps {
            sync_cube();
            let k0 = k0b + (step + 1usize) * BK;
            store_acts(a, &mut as_sm, li, wg_row, k0, in_dim, m);
            store_w(
                &mut ws,
                w,
                tab,
                scale,
                scale_base1,
                k0,
                wg_col,
                in_dim,
                kind,
            );
            sync_cube();
        }
    }

    let plane = slice * m * out_dim;
    let cbase = wg_col + tc * 4usize;
    let r0 = wg_row + tr * 4usize;
    if r0 < m {
        out[plane + r0 * out_dim + cbase] = acc0.extract(0usize);
        out[plane + r0 * out_dim + cbase + 1usize] = acc0.extract(1usize);
        out[plane + r0 * out_dim + cbase + 2usize] = acc0.extract(2usize);
        out[plane + r0 * out_dim + cbase + 3usize] = acc0.extract(3usize);
    }
    let r1 = r0 + 1usize;
    if r1 < m {
        out[plane + r1 * out_dim + cbase] = acc1.extract(0usize);
        out[plane + r1 * out_dim + cbase + 1usize] = acc1.extract(1usize);
        out[plane + r1 * out_dim + cbase + 2usize] = acc1.extract(2usize);
        out[plane + r1 * out_dim + cbase + 3usize] = acc1.extract(3usize);
    }
    let r2 = r0 + 2usize;
    if r2 < m {
        out[plane + r2 * out_dim + cbase] = acc2.extract(0usize);
        out[plane + r2 * out_dim + cbase + 1usize] = acc2.extract(1usize);
        out[plane + r2 * out_dim + cbase + 2usize] = acc2.extract(2usize);
        out[plane + r2 * out_dim + cbase + 3usize] = acc2.extract(3usize);
    }
    let r3 = r0 + 3usize;
    if r3 < m {
        out[plane + r3 * out_dim + cbase] = acc3.extract(0usize);
        out[plane + r3 * out_dim + cbase + 1usize] = acc3.extract(1usize);
        out[plane + r3 * out_dim + cbase + 2usize] = acc3.extract(2usize);
        out[plane + r3 * out_dim + cbase + 3usize] = acc3.extract(3usize);
    }
    let r4 = wg_row + BM / 2usize + tr * 4usize;
    if r4 < m {
        out[plane + r4 * out_dim + cbase] = acc4.extract(0usize);
        out[plane + r4 * out_dim + cbase + 1usize] = acc4.extract(1usize);
        out[plane + r4 * out_dim + cbase + 2usize] = acc4.extract(2usize);
        out[plane + r4 * out_dim + cbase + 3usize] = acc4.extract(3usize);
    }
    let r5 = r4 + 1usize;
    if r5 < m {
        out[plane + r5 * out_dim + cbase] = acc5.extract(0usize);
        out[plane + r5 * out_dim + cbase + 1usize] = acc5.extract(1usize);
        out[plane + r5 * out_dim + cbase + 2usize] = acc5.extract(2usize);
        out[plane + r5 * out_dim + cbase + 3usize] = acc5.extract(3usize);
    }
    let r6 = r4 + 2usize;
    if r6 < m {
        out[plane + r6 * out_dim + cbase] = acc6.extract(0usize);
        out[plane + r6 * out_dim + cbase + 1usize] = acc6.extract(1usize);
        out[plane + r6 * out_dim + cbase + 2usize] = acc6.extract(2usize);
        out[plane + r6 * out_dim + cbase + 3usize] = acc6.extract(3usize);
    }
    let r7 = r4 + 3usize;
    if r7 < m {
        out[plane + r7 * out_dim + cbase] = acc7.extract(0usize);
        out[plane + r7 * out_dim + cbase + 1usize] = acc7.extract(1usize);
        out[plane + r7 * out_dim + cbase + 2usize] = acc7.extract(2usize);
        out[plane + r7 * out_dim + cbase + 3usize] = acc7.extract(3usize);
    }
    let cbase2 = wg_col + 64usize + tc * 4usize;
    if r0 < m {
        out[plane + r0 * out_dim + cbase2] = acc8.extract(0usize);
        out[plane + r0 * out_dim + cbase2 + 1usize] = acc8.extract(1usize);
        out[plane + r0 * out_dim + cbase2 + 2usize] = acc8.extract(2usize);
        out[plane + r0 * out_dim + cbase2 + 3usize] = acc8.extract(3usize);
    }
    if r1 < m {
        out[plane + r1 * out_dim + cbase2] = acc9.extract(0usize);
        out[plane + r1 * out_dim + cbase2 + 1usize] = acc9.extract(1usize);
        out[plane + r1 * out_dim + cbase2 + 2usize] = acc9.extract(2usize);
        out[plane + r1 * out_dim + cbase2 + 3usize] = acc9.extract(3usize);
    }
    if r2 < m {
        out[plane + r2 * out_dim + cbase2] = acc10.extract(0usize);
        out[plane + r2 * out_dim + cbase2 + 1usize] = acc10.extract(1usize);
        out[plane + r2 * out_dim + cbase2 + 2usize] = acc10.extract(2usize);
        out[plane + r2 * out_dim + cbase2 + 3usize] = acc10.extract(3usize);
    }
    if r3 < m {
        out[plane + r3 * out_dim + cbase2] = acc11.extract(0usize);
        out[plane + r3 * out_dim + cbase2 + 1usize] = acc11.extract(1usize);
        out[plane + r3 * out_dim + cbase2 + 2usize] = acc11.extract(2usize);
        out[plane + r3 * out_dim + cbase2 + 3usize] = acc11.extract(3usize);
    }
    if r4 < m {
        out[plane + r4 * out_dim + cbase2] = acc12.extract(0usize);
        out[plane + r4 * out_dim + cbase2 + 1usize] = acc12.extract(1usize);
        out[plane + r4 * out_dim + cbase2 + 2usize] = acc12.extract(2usize);
        out[plane + r4 * out_dim + cbase2 + 3usize] = acc12.extract(3usize);
    }
    if r5 < m {
        out[plane + r5 * out_dim + cbase2] = acc13.extract(0usize);
        out[plane + r5 * out_dim + cbase2 + 1usize] = acc13.extract(1usize);
        out[plane + r5 * out_dim + cbase2 + 2usize] = acc13.extract(2usize);
        out[plane + r5 * out_dim + cbase2 + 3usize] = acc13.extract(3usize);
    }
    if r6 < m {
        out[plane + r6 * out_dim + cbase2] = acc14.extract(0usize);
        out[plane + r6 * out_dim + cbase2 + 1usize] = acc14.extract(1usize);
        out[plane + r6 * out_dim + cbase2 + 2usize] = acc14.extract(2usize);
        out[plane + r6 * out_dim + cbase2 + 3usize] = acc14.extract(3usize);
    }
    if r7 < m {
        out[plane + r7 * out_dim + cbase2] = acc15.extract(0usize);
        out[plane + r7 * out_dim + cbase2 + 1usize] = acc15.extract(1usize);
        out[plane + r7 * out_dim + cbase2 + 2usize] = acc15.extract(2usize);
        out[plane + r7 * out_dim + cbase2 + 3usize] = acc15.extract(3usize);
    }
}

/// Sum split-K planes in slice order. One thread per output element.
#[cube(launch)]
fn splitk_reduce(part: &[f32], out: &mut [f32], n: usize, splits: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let mut acc = 0.0f32;
        for s in 0..splits {
            acc += part[s * n + i];
        }
        out[i] = acc;
    }
}
