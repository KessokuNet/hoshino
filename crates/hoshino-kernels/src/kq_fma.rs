//! Prefill GEMM for gfx803.
//!
//! RADV does not accelerate packed int8 dots on this card, so this is infr's
//! `native_gemm_kq_fma` tile: one 32-wide K slice of a 128×128 output tile lives
//! in shared memory as vec4s of consecutive rows and columns, and every thread
//! FMAs an 8×8 register block from those vec4s. A lane writes whole vec4s (four
//! rows, or four columns, at one K) so the store is not a read-modify-write of
//! a shared vector. The packed matrix is what stays in VRAM. K is split into
//! superblock-aligned slices when the tile grid would otherwise leave compute
//! units idle, and a second kernel sums those planes.

#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::{f16_bits_to_f32, f16_word_at, i8_from_bits, k4_scale_min, word_at};

use crate::ops::arg;

/// Token rows one workgroup covers.
const BM: usize = 128;
/// Output columns one workgroup covers. 128, not 64, so an activation row is
/// reloaded half as often: a 9216-wide projection was rereading the 256-token
/// panel 144 times.
const BN: usize = 128;
/// K elements staged into shared memory at once.
const BK: usize = 32;

/// Comptime tag for [`kq_fma`]. Matches the order of the `comptime!` branches.
pub const FMT_Q4K: u32 = 0;
pub const FMT_Q5K: u32 = 1;
pub const FMT_Q6K: u32 = 2;
/// Upstream Q2_0, group 64. Same tile as the K-quants: one scale, then the
/// four 2-bit codes in a byte become `(code - 1) * d`.
pub const FMT_Q2_0: u32 = 3;
/// PQ2_0, group 128. Same code math as [`FMT_Q2_0`], different block length.
pub const FMT_PQ2_0: u32 = 4;

/// `true` when the tile grid covers the shape exactly. Ragged N or a K that is
/// not a whole number of superblocks stays on the token-tile matmul.
pub fn covers(out_dim: usize, in_dim: usize) -> bool {
    out_dim > 0 && out_dim.is_multiple_of(BN) && in_dim > 0 && in_dim.is_multiple_of(256)
}

/// `out[m, out_dim] = a[m, in_dim] × dequant(w)ᵀ`. `w` is a packed K-quant row-major
/// matrix; `fmt` is [`FMT_Q4K`], [`FMT_Q5K`] or [`FMT_Q6K`].
pub fn launch(
    client: &Client,
    w: &Handle,
    a: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    fmt: u32,
) {
    assert!(
        covers(out_dim, in_dim) && m > 0 && fmt <= FMT_PQ2_0,
        "kq_fma shape out={out_dim} in={in_dim} m={m} fmt={fmt}"
    );
    let tiles_n = (out_dim / BN) as u32;
    let tiles_m = m.div_ceil(BM) as u32;
    let splits = split_count(m, in_dim, out_dim);
    // One plane per K slice when the reduction is split. The pool recycles it;
    // `splitk_reduce` writes the caller's `out`. One slice writes `out` directly.
    let dst = if splits == 1 {
        out.clone()
    } else {
        client.empty(splits * m * out_dim * 4)
    };
    kq_fma::launch(
        client,
        CubeCount::Static(tiles_n, tiles_m, splits as u32),
        CubeDim::new_1d(256),
        arg(w, 1),
        arg(a, m * in_dim),
        arg(&dst, splits * m * out_dim),
        out_dim,
        in_dim,
        m,
        splits,
        fmt,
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

/// K slices for one dispatch. Same rule as infr's `kq_fma_split_plan`: enough
/// slices, at most 8, that the tile grid reaches about 8 workgroups per CU on a
/// 36-CU GCN part. A slice is a whole number of 256-element superblocks, so the
/// count halves until that holds. A grid that is already full stays at one slice.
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

/// Shapes the 64-wide tile does not cover: a handful of rows (the 32-wide
/// `ssm_beta` / `ssm_alpha` projections) and at most 256 tokens.
pub fn short_covers(out_dim: usize, in_dim: usize, m: usize) -> bool {
    out_dim > 0
        && out_dim < BN
        && in_dim > 0
        && in_dim.is_multiple_of(256)
        && in_dim <= 4096
        && m > 0
        && m <= 256
}

pub fn short_launch(
    client: &Client,
    w: &Handle,
    a: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    fmt: u32,
) {
    assert!(
        short_covers(out_dim, in_dim, m) && fmt <= FMT_PQ2_0,
        "short_row shape out={out_dim} in={in_dim} m={m} fmt={fmt}"
    );
    short_row::launch(
        client,
        CubeCount::Static(out_dim as u32, 1, 1),
        CubeDim::new_1d(256),
        arg(w, 1),
        arg(a, m * in_dim),
        arg(out, m * out_dim),
        out_dim,
        in_dim,
        m,
        fmt,
    );
}

/// One workgroup per output row. The row is dequantized into shared once and
/// dotted against every token, instead of the token-tile kernel relaunching
/// the unpack for four tokens at a time.
#[cube(launch)]
fn short_row(
    w: &[u32],
    a: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    #[comptime] fmt: u32,
) {
    let row = CUBE_POS_X as usize;
    let t = UNIT_POS_X as usize;
    let mut ws = Shared::<[f32]>::new_slice(4096usize);
    let mut e = t;
    while e < in_dim {
        ws[e] = weight_at(w, row, e, in_dim, fmt);
        e += 256usize;
    }
    sync_cube();
    if t < m {
        let mut acc = 0.0f32;
        for k in 0..in_dim {
            acc += ws[k] * a[t * in_dim + k];
        }
        out[t * out_dim + row] = acc;
    }
}

#[cube]
fn u8_at(w: &[u32], off: usize) -> u32 {
    let aligned = off - off % 4usize;
    let word = word_at(w, aligned);
    let sh = (off % 4usize) * 8usize;
    (word >> u32::cast_from(sh)) & 0xFFu32
}

/// One Q4_K weight at element `e` of row `row`.
#[cube]
fn q4k_at(w: &[u32], row: usize, e: usize, in_dim: usize) -> f32 {
    let nb = in_dim / 256usize;
    let block = e / 256usize;
    let ebase = e % 256usize;
    let bw = (row * nb + block) * 36usize;
    let hdr = w[bw];
    let d = f16_bits_to_f32(hdr & 0xFFFFu32);
    let dmin = f16_bits_to_f32(hdr >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = ebase / 64usize;
    let within = ebase % 64usize;
    let l = if within >= 32usize {
        within - 32usize
    } else {
        within
    };
    let j = if within >= 32usize {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let (sc, mn) = k4_scale_min(s0, s1, s2, j);
    let qs = 16usize + g * 32usize + l;
    let word = w[bw + qs / 4usize];
    let sh = (l % 4usize) * 8usize;
    let byte = (word >> u32::cast_from(sh)) & 0xFFu32;
    let nib = if within >= 32usize {
        byte >> 4u32
    } else {
        byte & 0x0Fu32
    };
    d * f32::cast_from(sc) * f32::cast_from(nib) - dmin * f32::cast_from(mn)
}

/// One Q5_K weight at element `e` of row `row`.
#[cube]
fn q5k_at(w: &[u32], row: usize, e: usize, in_dim: usize) -> f32 {
    let nb = in_dim / 256usize;
    let block = e / 256usize;
    let ebase = e % 256usize;
    let bw = (row * nb + block) * 44usize;
    let hdr = w[bw];
    let d = f16_bits_to_f32(hdr & 0xFFFFu32);
    let dmin = f16_bits_to_f32(hdr >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = ebase / 64usize;
    let within = ebase % 64usize;
    let l = if within >= 32usize {
        within - 32usize
    } else {
        within
    };
    let j = if within >= 32usize {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let (sc, mn) = k4_scale_min(s0, s1, s2, j);
    let qh_word = w[bw + 4usize + l / 4usize];
    let qh = (qh_word >> u32::cast_from((l % 4usize) * 8usize)) & 0xFFu32;
    let qs_off = 48usize + g * 32usize + l;
    let qs_word = w[bw + qs_off / 4usize];
    let qs = (qs_word >> u32::cast_from((qs_off % 4usize) * 8usize)) & 0xFFu32;
    let nib = if within >= 32usize {
        qs >> 4u32
    } else {
        qs & 0x0Fu32
    };
    let bit = if within >= 32usize {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let fifth = if (qh & (1u32 << u32::cast_from(bit))) != 0u32 {
        16u32
    } else {
        0u32
    };
    let q = nib + fifth;
    d * f32::cast_from(sc) * f32::cast_from(q) - dmin * f32::cast_from(mn)
}

/// One Q6_K weight at element `e` of row `row`.
#[cube]
fn q6k_at(w: &[u32], row: usize, e: usize, in_dim: usize) -> f32 {
    let nb = in_dim / 256usize;
    let block = e / 256usize;
    let ebase = e % 256usize;
    let base = (row * nb + block) * 210usize;
    let d = f16_word_at(w, base + 208usize);
    let h = ebase / 128usize;
    let rem = ebase % 128usize;
    let group = rem / 32usize;
    let l = rem % 32usize;
    let ql = u8_at(w, base + h * 64usize + (group % 2usize) * 32usize + l);
    let qh = u8_at(w, base + 128usize + h * 32usize + l);
    let sc = i8_from_bits(u8_at(
        w,
        base + 192usize + h * 8usize + l / 16usize + group * 2usize,
    ));
    let nib = if group >= 2usize {
        ql >> 4u32
    } else {
        ql & 0x0Fu32
    };
    let hi = (qh >> u32::cast_from(group * 2usize)) & 3u32;
    let bits = nib | (hi << 4u32);
    d * sc * (f32::cast_from(bits) - 32.0f32)
}

#[cube]
fn weight_at(w: &[u32], row: usize, e: usize, in_dim: usize, #[comptime] fmt: u32) -> f32 {
    if comptime!(fmt == FMT_Q4K) {
        q4k_at(w, row, e, in_dim)
    } else if comptime!(fmt == FMT_Q5K) {
        q5k_at(w, row, e, in_dim)
    } else if comptime!(fmt == FMT_Q2_0) {
        q2_at(w, row, e, in_dim, 64usize, 18usize)
    } else if comptime!(fmt == FMT_PQ2_0) {
        q2_at(w, row, e, in_dim, 128usize, 34usize)
    } else {
        q6k_at(w, row, e, in_dim)
    }
}

/// One Q2_0 or PQ2_0 weight. The block scale sits on a 2-byte boundary
/// (`18` and `34` are both `2 mod 4`), and the code is two bits.
#[cube]
fn q2_at(
    w: &[u32],
    row: usize,
    e: usize,
    in_dim: usize,
    #[comptime] elems: usize,
    #[comptime] block_bytes: usize,
) -> f32 {
    let nb = in_dim / elems;
    let block = e / elems;
    let ebase = e % elems;
    let base = (row * nb + block) * block_bytes;
    let d = f16_word_at(w, base);
    let byte = u8_at(w, base + 2usize + ebase / 4usize);
    let code = (byte >> u32::cast_from((ebase % 4usize) * 2usize)) & 3u32;
    (f32::cast_from(code) - 1.0f32) * d
}

/// Stage 4×4 activation vec4s (four consecutive rows, four K) for this lane.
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

/// Stage two weight vec4s (four consecutive columns, two K) for this lane.
/// Stage one 4×4 weight tile: four consecutive K, four consecutive columns.
///
/// `k0 + kbase` is a multiple of 4 and stays inside one scale group, so each
/// column pays for its block header once and the four nibbles come from one
/// packed word. Decoding them one element at a time re-read that header
/// sixteen times per tile and dominated the Q6 GEMM.
#[cube]
fn store_w(
    ws: &mut Shared<[Vector<f32, Const<4>>]>,
    w: &[u32],
    k0: usize,
    wg_col: usize,
    in_dim: usize,
    #[comptime] fmt: u32,
) {
    let li = UNIT_POS_X as usize;
    let col4 = li % 32usize;
    let kbase = (li / 32usize) * 4usize;
    let col0 = wg_col + col4 * 4usize;
    let e0 = k0 + kbase;
    let c0 = weight_four(w, col0, e0, in_dim, fmt);
    let c1 = weight_four(w, col0 + 1usize, e0, in_dim, fmt);
    let c2 = weight_four(w, col0 + 2usize, e0, in_dim, fmt);
    let c3 = weight_four(w, col0 + 3usize, e0, in_dim, fmt);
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

/// Four consecutive weights of one row, header loaded once. `e0` is a
/// multiple of 4 and the four elements share a scale group.
#[cube]
fn weight_four(
    w: &[u32],
    row: usize,
    e0: usize,
    in_dim: usize,
    #[comptime] fmt: u32,
) -> Vector<f32, Const<4>> {
    if comptime!(fmt == FMT_Q4K) {
        q4k_four(w, row, e0, in_dim)
    } else if comptime!(fmt == FMT_Q5K) {
        q5k_four(w, row, e0, in_dim)
    } else if comptime!(fmt == FMT_Q2_0) {
        q2_four(w, row, e0, in_dim, 64usize, 18usize)
    } else if comptime!(fmt == FMT_PQ2_0) {
        q2_four(w, row, e0, in_dim, 128usize, 34usize)
    } else {
        q6k_four(w, row, e0, in_dim)
    }
}

/// Four Q2_0 or PQ2_0 weights. `e0` is a multiple of 4, so the four codes are
/// one byte and the block scale is loaded once. Code `11` is `+2`, not zero.
#[cube]
fn q2_four(
    w: &[u32],
    row: usize,
    e0: usize,
    in_dim: usize,
    #[comptime] elems: usize,
    #[comptime] block_bytes: usize,
) -> Vector<f32, Const<4>> {
    let nb = in_dim / elems;
    let block = e0 / elems;
    let ebase = e0 % elems;
    let base = (row * nb + block) * block_bytes;
    let d = f16_word_at(w, base);
    let byte = u8_at(w, base + 2usize + ebase / 4usize);
    let mut out = Vector::<f32, Const<4>>::broadcast(0.0f32);
    #[unroll]
    for t in 0..4usize {
        let code = (byte >> u32::cast_from(t * 2usize)) & 3u32;
        out.insert(t, (f32::cast_from(code) - 1.0f32) * d);
    }
    out
}

#[cube]
fn q4k_four(w: &[u32], row: usize, e0: usize, in_dim: usize) -> Vector<f32, Const<4>> {
    let nb = in_dim / 256usize;
    let block = e0 / 256usize;
    let ebase = e0 % 256usize;
    let bw = (row * nb + block) * 36usize;
    let hdr = w[bw];
    let d = f16_bits_to_f32(hdr & 0xFFFFu32);
    let dmin = f16_bits_to_f32(hdr >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = ebase / 64usize;
    let within = ebase % 64usize;
    let l = if within >= 32usize {
        within - 32usize
    } else {
        within
    };
    let j = if within >= 32usize {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let (sc, mn) = k4_scale_min(s0, s1, s2, j);
    let scale = d * f32::cast_from(sc);
    let min = dmin * f32::cast_from(mn);
    let high = within >= 32usize;
    let qs = 16usize + g * 32usize + l;
    let word = w[bw + qs / 4usize];
    let mut out = Vector::<f32, Const<4>>::broadcast(0.0f32);
    #[unroll]
    for t in 0..4usize {
        let byte = (word >> u32::cast_from(t * 8usize)) & 0xFFu32;
        let nib = if high { byte >> 4u32 } else { byte & 0x0Fu32 };
        out.insert(t, scale * f32::cast_from(nib) - min);
    }
    out
}

#[cube]
fn q5k_four(w: &[u32], row: usize, e0: usize, in_dim: usize) -> Vector<f32, Const<4>> {
    let nb = in_dim / 256usize;
    let block = e0 / 256usize;
    let ebase = e0 % 256usize;
    let bw = (row * nb + block) * 44usize;
    let hdr = w[bw];
    let d = f16_bits_to_f32(hdr & 0xFFFFu32);
    let dmin = f16_bits_to_f32(hdr >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = ebase / 64usize;
    let within = ebase % 64usize;
    let l = if within >= 32usize {
        within - 32usize
    } else {
        within
    };
    let j = if within >= 32usize {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let (sc, mn) = k4_scale_min(s0, s1, s2, j);
    let scale = d * f32::cast_from(sc);
    let min = dmin * f32::cast_from(mn);
    let high = within >= 32usize;
    let bit = if high {
        g * 2usize + 1usize
    } else {
        g * 2usize
    };
    let qh_word = w[bw + 4usize + l / 4usize];
    let qs_off = 48usize + g * 32usize + l;
    let qs_word = w[bw + qs_off / 4usize];
    let mut out = Vector::<f32, Const<4>>::broadcast(0.0f32);
    #[unroll]
    for t in 0..4usize {
        let sh = u32::cast_from(t * 8usize);
        let qh = (qh_word >> sh) & 0xFFu32;
        let qs = (qs_word >> sh) & 0xFFu32;
        let nib = if high { qs >> 4u32 } else { qs & 0x0Fu32 };
        let fifth = if (qh & (1u32 << u32::cast_from(bit))) != 0u32 {
            16u32
        } else {
            0u32
        };
        out.insert(t, scale * f32::cast_from(nib + fifth) - min);
    }
    out
}

#[cube]
fn q6k_four(w: &[u32], row: usize, e0: usize, in_dim: usize) -> Vector<f32, Const<4>> {
    let nb = in_dim / 256usize;
    let block = e0 / 256usize;
    let ebase = e0 % 256usize;
    let base = (row * nb + block) * 210usize;
    let d = f16_word_at(w, base + 208usize);
    let h = ebase / 128usize;
    let rem = ebase % 128usize;
    let group = rem / 32usize;
    let l = rem % 32usize;
    // Q6_K blocks are 210 bytes, so a block can start on a half-word. `word_at`
    // assembles the four bytes from whichever words they straddle.
    let ql_word = word_at(w, base + h * 64usize + (group % 2usize) * 32usize + l);
    let qh_word = word_at(w, base + 128usize + h * 32usize + l);
    let sc = i8_from_bits(u8_at(
        w,
        base + 192usize + h * 8usize + l / 16usize + group * 2usize,
    ));
    let high = group >= 2usize;
    let hi_shift = u32::cast_from(group * 2usize);
    let mut out = Vector::<f32, Const<4>>::broadcast(0.0f32);
    #[unroll]
    for t in 0..4usize {
        let sh = u32::cast_from(t * 8usize);
        let ql = (ql_word >> sh) & 0xFFu32;
        let qh = (qh_word >> sh) & 0xFFu32;
        let nib = if high { ql >> 4u32 } else { ql & 0x0Fu32 };
        let bits = nib | (((qh >> hi_shift) & 3u32) << 4u32);
        out.insert(t, d * sc * (f32::cast_from(bits) - 32.0f32));
    }
    out
}

#[cube(launch)]
fn kq_fma(
    w: &[u32],
    a: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    splits: usize,
    #[comptime] fmt: u32,
) {
    let li = UNIT_POS_X as usize;
    let tr = li % 16usize;
    let tc = li / 16usize;
    let wg_row = CUBE_POS_Y as usize * BM;
    let wg_col = CUBE_POS_X as usize * BN;
    let slice = CUBE_POS_Z as usize;
    // `in_dim` is a multiple of `256 * splits`, so each slice starts on a superblock.
    let k_slice = in_dim / splits;
    let k0b = slice * k_slice;

    // BK * (BM/4) and BK * (BN/4) vec4s: one K-slice, rows and columns packed.
    let mut as_sm = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    // BK * (BN/4) = 32 * 32 vec4s.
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
    store_w(&mut ws, w, k0b, wg_col, in_dim, fmt);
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
            store_w(&mut ws, w, k0, wg_col, in_dim, fmt);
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
    // Second 64 columns of the 128-wide tile. tc is 0..15, so this is columns
    // 64..127 of the workgroup, not a second pass over the first half.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_tile_covers_qwen35_projections() {
        assert!(covers(9216, 2560));
        assert!(covers(2560, 9216));
        assert!(covers(8192, 2560));
        assert!(covers(4096, 2560));
        // Bonsai 9B: qkv, both FFN mats, and the tied head.
        assert!(covers(8192, 4096));
        assert!(covers(12288, 4096));
        assert!(covers(4096, 12288));
        assert!(covers(248320, 4096));
        assert!(
            !covers(32, 2560),
            "32-wide rows use short_row, not the 64 tile"
        );
        assert!(short_covers(32, 2560, 256));
        assert!(!covers(64, 128));
        assert!(!covers(0, 256));
        // ffn_gate already has 144 groups, so two K slices. ffn_down has 40, so four.
        assert_eq!(split_count(256, 2560, 9216), 2);
        assert_eq!(split_count(256, 9216, 2560), 4);
    }

    fn pattern(block_bytes: usize, out_dim: usize, in_dim: usize) -> Vec<u8> {
        let nb = in_dim / 256;
        let mut w = vec![0u8; out_dim * nb * block_bytes + 4];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i * 17 + 3) % 251) as u8;
        }
        // Random bytes make an f16 scale a NaN. Pin the block scale to 1.
        let blocks = out_dim * nb;
        for b in 0..blocks {
            let off = b * block_bytes;
            if block_bytes == 210 {
                w[off + 208] = 0x00;
                w[off + 209] = 0x3c;
                for i in 0..16 {
                    w[off + 192 + i] = 1;
                }
            } else {
                w[off] = 0x00;
                w[off + 1] = 0x3c;
                w[off + 2] = 0x00;
                w[off + 3] = 0x38;
            }
        }
        w
    }

    fn pattern_acts(m: usize, k: usize) -> Vec<f32> {
        let mut x = Vec::with_capacity(m * k);
        for t in 0..m {
            for i in 0..k {
                x.push((i * 3 + t * 5) as f32 * 0.01 - 0.7);
            }
        }
        x
    }

    fn row_dot(kind: u32, weights: &[u8], k: usize, row: usize, x: &[f32]) -> f32 {
        let bytes = hoshino_num::row_bytes(kind, k).unwrap();
        let row_w =
            hoshino_num::dequant_row(kind, &weights[row * bytes..(row + 1) * bytes], k).unwrap();
        row_w.iter().zip(x).map(|(w, a)| w * a).sum()
    }

    fn check(
        client: &cubecl_runtime::client::Client,
        fmt: u32,
        kind: u32,
        block: usize,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let weights = pattern(block, n, k);
        let x = pattern_acts(m, k);
        let wh = client.create_from_slice(&weights);
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh = client.create_from_slice(&xbytes);
        let out = client.empty(m * n * 4);
        launch(client, &wh, &xh, &out, n, k, m, fmt);
        let got: Vec<f32> = client
            .read_one(out)
            .expect("read kq_fma")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let spots = [(0usize, 0usize), (m / 2, n / 2), (m - 1, n - 1), (1, 3)];
        for (t, r) in spots {
            let want = row_dot(kind, &weights, k, r, &x[t * k..(t + 1) * k]);
            let g = got[t * n + r];
            let tol = 2e-3 * (1.0 + want.abs());
            assert!(
                (g - want).abs() <= tol.max(2e-3),
                "fmt={fmt} m={m} n={n} k={k} t={t} r={r}: got {g} want {want}"
            );
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn kq_fma_q4k_matches_f32_oracle() {
        let client = crate::probe_client();
        for (m, n, k) in [
            (5usize, 128usize, 256usize),
            (128, 128, 512),
            (130, 128, 256),
        ] {
            check(&client, FMT_Q4K, hoshino_num::ggml::Q4_K, 144, m, n, k);
            check(&client, FMT_Q5K, hoshino_num::ggml::Q5_K, 176, m, n, k);
            check(&client, FMT_Q6K, hoshino_num::ggml::Q6_K, 210, m, n, k);
        }
        // 32-wide rows (ssm_beta / ssm_alpha) take the short-row kernel.
        {
            let (m, n, k) = (256usize, 32usize, 2560usize);
            let weights = pattern(176, n, k);
            let x = pattern_acts(m, k);
            let wh = client.create_from_slice(&weights);
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let xh = client.create_from_slice(&xbytes);
            let out = client.empty(m * n * 4);
            short_launch(&client, &wh, &xh, &out, n, k, m, FMT_Q5K);
            let got: Vec<f32> = client
                .read_one(out)
                .expect("read short")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for (t, r) in [(0usize, 0usize), (3, 7), (255, 31)] {
                let want = row_dot(
                    hoshino_num::ggml::Q5_K,
                    &weights,
                    k,
                    r,
                    &x[t * k..(t + 1) * k],
                );
                let g = got[t * n + r];
                let tol = 2e-3 * (1.0 + want.abs());
                assert!(
                    (g - want).abs() <= tol.max(2e-3),
                    "short t={t} r={r}: got {g} want {want}"
                );
            }
        }

        let (m, n, k) = (256usize, 9216usize, 2560usize);
        let weights = pattern(144, n, k);
        let x = pattern_acts(m, k);
        let wh = client.create_from_slice(&weights);
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh = client.create_from_slice(&xbytes);
        let out = client.empty(m * n * 4);
        launch(&client, &wh, &xh, &out, n, k, m, FMT_Q4K);
        let got: Vec<f32> = client
            .read_one(out.clone())
            .expect("read ffn")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (t, r) in [(0usize, 0usize), (7, 100), (255, 9215)] {
            let want = row_dot(
                hoshino_num::ggml::Q4_K,
                &weights,
                k,
                r,
                &x[t * k..(t + 1) * k],
            );
            let g = got[t * n + r];
            let tol = 2e-3 * (1.0 + want.abs());
            assert!(
                (g - want).abs() <= tol.max(2e-3),
                "ffn t={t} r={r}: got {g} want {want}"
            );
        }

        let reps = 4u32;
        let start = std::time::Instant::now();
        for _ in 0..reps {
            launch(&client, &wh, &xh, &out, n, k, m, FMT_Q4K);
        }
        client.read_one(out.clone()).expect("sync kq_fma");
        let kq_ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
        eprintln!("ffn_gate {m}x{n}x{k}: kq_fma {kq_ms:.2} ms");

        let (n2, k2) = (2560usize, 9216usize);
        let w6 = pattern(210, n2, k2);
        let x6 = pattern_acts(m, k2);
        let wh6 = client.create_from_slice(&w6);
        let xb6: Vec<u8> = x6.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh6 = client.create_from_slice(&xb6);
        let out6 = client.empty(m * n2 * 4);
        launch(&client, &wh6, &xh6, &out6, n2, k2, m, FMT_Q6K);
        client.read_one(out6.clone()).expect("warmup q6");
        let start = std::time::Instant::now();
        for _ in 0..reps {
            launch(&client, &wh6, &xh6, &out6, n2, k2, m, FMT_Q6K);
        }
        client.read_one(out6).expect("sync q6");
        let q6_ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
        eprintln!("ffn_down {m}x{n2}x{k2}: kq_fma q6 {q6_ms:.2} ms");
    }

    fn q2_pattern(block_bytes: usize, elems: usize, out_dim: usize, in_dim: usize) -> Vec<u8> {
        let nb = in_dim / elems;
        // `word_at` reads the next word when a scale or code byte is unaligned.
        let mut w = vec![0u8; out_dim * nb * block_bytes + 8];
        for (i, b) in w.iter_mut().enumerate() {
            *b = ((i * 17 + 3) % 251) as u8;
        }
        for b in 0..(out_dim * nb) {
            let off = b * block_bytes;
            w[off] = 0x00;
            w[off + 1] = 0x3c;
        }
        w
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn kq_fma_q2_matches_f32_oracle() {
        let client = crate::probe_client();
        for (fmt, kind, bytes, elems) in [
            (FMT_Q2_0, hoshino_num::ggml::Q2_0, 18usize, 64usize),
            (FMT_PQ2_0, hoshino_num::ggml::PQ2_0, 34, 128),
        ] {
            for (m, n, k) in [
                (5usize, 128usize, 256usize),
                (128, 256, 512),
                (130, 128, 2048),
            ] {
                let weights = q2_pattern(bytes, elems, n, k);
                let x = pattern_acts(m, k);
                let wh = client.create_from_slice(&weights);
                let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                let xh = client.create_from_slice(&xbytes);
                let out = client.empty(m * n * 4);
                launch(&client, &wh, &xh, &out, n, k, m, fmt);
                let got: Vec<f32> = client
                    .read_one(out)
                    .expect("read q2 tile")
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                for (t, r) in [(0usize, 0usize), (m / 2, n / 2), (m - 1, n - 1)] {
                    let want = row_dot(kind, &weights, k, r, &x[t * k..(t + 1) * k]);
                    let g = got[t * n + r];
                    let tol = 2e-3 * (1.0 + want.abs());
                    assert!(
                        (g - want).abs() <= tol.max(2e-3),
                        "fmt={fmt} m={m} n={n} k={k} t={t} r={r}: got {g} want {want}"
                    );
                }
            }
        }
    }
}
