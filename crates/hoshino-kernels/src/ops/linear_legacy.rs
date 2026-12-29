//! Format-specific matvec/matmul kernels: ternary, elastic, IQ and BF16.

use cubecl::prelude::*;
use hoshino_num::{
    eq_slice_dot, eq_slice_dot4, iq1_m_chunk, iq1_s_chunk, iq1_s_chunk4, iq2_s_chunk, iq2_s_chunk4,
    iq2_xs_chunk, iq2_xs_chunk4, iq2_xxs_chunk, iq2_xxs_chunk4, iq3_s_chunk, iq3_s_chunk4,
    iq3_xxs_chunk, iq3_xxs_chunk4, iq4_nl_chunk, iq4_xs_chunk, iq4_xs_chunk4, p5_slice_dot,
    q8_f32, t3_slice_dot, u27_slice_dot, u81_slice_dot,
};

use super::{clamp_row, ROWS_PER_GROUP, ROWS_PER_LANE};

const TOKENS_PER_TILE: usize = 4;


/// P5_1, U27_1, T3_2 and U81_1. `kind` picks the slice dot; the block geometry
/// is `elems` and `block_bytes`, the same split as the Q2 kernels.
#[cube(launch)]
pub fn matvec_ternary(
    w: &[u32],
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
    y: &[u32],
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
        29u32 => iq1_m_chunk(w, base, chunk, y, ys, xbase, grid64),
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
    y: &[u32],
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
    y: &[u32],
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
            s0 += f0 * q8_f32(v, 0usize);
            s0 += f1 * q8_f32(v, 1usize);
            s0 += f2 * q8_f32(v, 2usize);
            s0 += f3 * q8_f32(v, 3usize);
            acc0 += ys[b] * s0;
            let c = w[base1 + b * 16usize + w0 * 2usize];
            let d = w[base1 + b * 16usize + w0 * 2usize + 1usize];
            let g0 = f32::reinterpret(c << 16u32);
            let g1 = f32::reinterpret(c & 0xFFFF0000u32);
            let g2 = f32::reinterpret(d << 16u32);
            let g3 = f32::reinterpret(d & 0xFFFF0000u32);
            let mut s1 = 0.0f32;
            s1 += g0 * q8_f32(v, 0usize);
            s1 += g1 * q8_f32(v, 1usize);
            s1 += g2 * q8_f32(v, 2usize);
            s1 += g3 * q8_f32(v, 3usize);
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
    y: &[u32],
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

