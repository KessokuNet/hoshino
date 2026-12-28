//! Magnitude Elastic trellis blocks (EQ1, EQ2, EQ4, EQ6, EQ8).
//!
//! A block holds 256 weights. The stored value is one unsigned E4M3 scale,
//! the packed 10-bit trellis state, then one 32-byte plane per level. EQ6 and
//! EQ8 append a second scale, at 1/16 of the first, and 128 bytes of 4-bit
//! residuals. The Hadamard sign mask is not in the block: this is the value
//! the reference decode returns.

use cubecl::prelude::*;

use crate::cube::word_at;

/// Weights in one Elastic block.
pub const QK_EQ: usize = 256;
pub const EQ1_BLOCK_BYTES: usize = 35;
pub const EQ2_BLOCK_BYTES: usize = 68;
pub const EQ3_BLOCK_BYTES: usize = 101;
pub const EQ4_BLOCK_BYTES: usize = 134;
pub const EQ6_BLOCK_BYTES: usize = 197;
pub const EQ8_BLOCK_BYTES: usize = 263;

/// Clamped SignSwap base, 512 rows of 4 lanes. The hash below indexes it.
const BASE: [i8; 2048] = include!("eq_base.inc");
/// The same table as bytes, for the device matvec's lookup.
pub const EQ_BASE: [i8; 2048] = BASE;

/// Decode one EQ1 block into `out`.
pub fn dequant_eq1(block: &[u8], out: &mut [f32]) {
    dequant(block, 1, false, out);
}

/// Decode one EQ2 block into `out`.
pub fn dequant_eq2(block: &[u8], out: &mut [f32]) {
    dequant(block, 2, false, out);
}

/// Decode one EQ3 block into `out`.
pub fn dequant_eq3(block: &[u8], out: &mut [f32]) {
    dequant(block, 3, false, out);
}

/// Decode one EQ4 block into `out`.
pub fn dequant_eq4(block: &[u8], out: &mut [f32]) {
    dequant(block, 4, false, out);
}

/// Decode one EQ6 block into `out`.
pub fn dequant_eq6(block: &[u8], out: &mut [f32]) {
    dequant(block, 2, true, out);
}

/// Decode one EQ8 block into `out`.
pub fn dequant_eq8(block: &[u8], out: &mut [f32]) {
    dequant(block, 4, true, out);
}

fn dequant(block: &[u8], planes: usize, residual: bool, out: &mut [f32]) {
    debug_assert!(out.len() >= QK_EQ);
    let scale = ue4m3(block[0]);
    let init_bytes = (10 * planes).div_ceil(8);
    let mut init_bits = 0u64;
    for i in 0..init_bytes {
        init_bits |= u64::from(block[1 + i]) << (8 * i);
    }
    let words_off = 1 + init_bytes;
    let mut acc = [0i32; QK_EQ];
    for k in 0..planes {
        let mut carry = ((init_bits >> (10 * k)) & 0x3ff) as u32;
        let plane = &block[words_off + k * 32..words_off + (k + 1) * 32];
        let mut lane = [0i32; QK_EQ];
        for g in 0..8 {
            let w = u32::from_le_bytes(plane[g * 4..g * 4 + 4].try_into().unwrap());
            let stream = (u64::from(carry) << 32) | u64::from(w);
            for q in 0..8 {
                let raw = ((stream >> (28 - 4 * q)) & 0x3fff) as u32;
                let sgn = raw >> 10;
                let low = (raw & 0x3ff) as usize;
                let h = (low as u32).wrapping_mul(0x9e37_79b1) >> 21;
                let perm = ((h >> 9) & 3) as usize;
                let idx = (h & 511) as usize;
                for j in 0..4 {
                    let v = i32::from(BASE[idx * 4 + (j ^ perm)]);
                    let signed = if ((sgn >> j) & 1) != 0 { -v } else { v };
                    lane[32 * g + 4 * q + j] = signed;
                }
            }
            carry = w & 0x3ff;
        }
        for i in 0..QK_EQ {
            acc[i] = acc[i].wrapping_shl(1).wrapping_add(lane[i]);
        }
    }
    if residual {
        let at = 1 + init_bytes + 32 * planes;
        let rel = ue4m3(block[at]) * 0.0625;
        let res = &block[at + 1..at + 1 + 128];
        for i in 0..QK_EQ {
            let byte = res[i / 2];
            let nib = if i % 2 == 0 { byte & 0xf } else { byte >> 4 };
            let q = 2 * i32::from(nib) - 15;
            out[i] = (acc[i] as f32 + rel * q as f32) * scale;
        }
    } else {
        for i in 0..QK_EQ {
            out[i] = acc[i] as f32 * scale;
        }
    }
}

/// Unsigned E4M3. The sign bit is ignored. `0x7f` is NaN, and a zero exponent
/// is the subnormal `m * 2^-9`.
fn ue4m3(byte: u8) -> f32 {
    let b = byte & 0x7f;
    if b == 0x7f {
        return f32::NAN;
    }
    let e = (b >> 3) & 0xf;
    let m = f32::from(b & 7);
    if e == 0 {
        return m * pow2(-9);
    }
    (8.0 + m) * pow2(i32::from(e) - 10)
}

fn pow2(exp: i32) -> f32 {
    f32::from_bits(((exp + 127) as u32) << 23)
}

/// Unsigned E4M3, byte in the low 8 bits of `byte`. `0x7f` is NaN; a zero
/// exponent is the subnormal `m * 2^-9`. The device twin of [`ue4m3`].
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

/// One 32-weight slice of an Elastic block, dotted with the Q8 activation.
/// `kind` selects the level count (and, for EQ6/EQ8, the residual plane).
#[cube]
pub fn eq_slice_dot(
    w: &[u32],
    tab: &[u32],
    base: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
    kind: u32,
) -> f32 {
    let mut planes = 4usize;
    if kind == 10101u32 {
        planes = 1usize;
    } else if kind == 10102u32 || kind == 10106u32 {
        planes = 2usize;
    } else if kind == 10103u32 {
        planes = 3usize;
    }
    let residual = kind == 10106u32 || kind == 10108u32;
    let init_bytes = (10usize * planes).div_ceil(8usize);
    let words_off = 1usize + init_bytes;
    let vec0 = xbase / 4usize;
    let mut dot_acc = 0i32;
    let mut k = 0usize;
    while k < planes {
        let bit = 10usize * k;
        let fword = word_at(w, base + 1usize + bit / 8usize);
        let init_plane = (fword >> u32::cast_from(bit % 8usize)) & 0x3ffu32;
        let plane = base + words_off + 32usize * k;
        let wg = word_at(w, plane + si * 4usize);
        let carry = if si == 0usize {
            init_plane
        } else {
            word_at(w, plane + (si - 1usize) * 4usize) & 0x3ffu32
        };
        let mut lane_dot = 0i32;
        let mut q = 0usize;
        while q < 8usize {
            let shift = 28usize - 4usize * q;
            let raw = if q >= 3usize {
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
            #[unroll]
            for jj in 0..4usize {
                let perm_j = jj ^ (perm as usize);
                let v = eq_base_byte(tab, idx * 4usize + perm_j);
                let signed = if ((sgn >> u32::cast_from(jj)) & 1u32) != 0u32 {
                    -v
                } else {
                    v
                };
                lane_dot += signed * y[vec0 + q].extract(jj);
            }
            q += 1usize;
        }
        dot_acc = dot_acc * 2i32 + lane_dot;
        k += 1usize;
    }
    let scale = eq_scale(word_at(w, base) & 0xFFu32);
    let mut total = f32::cast_from(dot_acc);
    if residual {
        let at = 1usize + init_bytes + 32usize * planes;
        let rel = eq_scale(word_at(w, base + at) & 0xFFu32) * 0.0625f32;
        let mut res_dot = 0i32;
        #[unroll]
        for m in 0..32usize {
            let word = word_at(w, base + at + 1usize + 16usize * si + m / 2usize);
            let byte = (word >> u32::cast_from((m % 2usize) * 8usize)) & 0xFFu32;
            let nib = if m % 2usize == 0usize {
                byte & 0xfu32
            } else {
                byte >> 4u32
            };
            let qv = 2i32 * i32::cast_from(nib) - 15i32;
            res_dot += qv * y[vec0 + m / 4usize].extract(m % 4usize);
        }
        total += rel * f32::cast_from(res_dot);
    }
    total * scale
}

/// One 32-weight slice of an Elastic block, dotted with four Q8 activation
/// rows at once. Each decoded weight is reused across the tile instead of
/// being unpacked per token, and every row is scaled by its own Q8 block scale.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn eq_slice_dot4(
    w: &[u32],
    tab: &[u32],
    base: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    kind: u32,
) -> (f32, f32, f32, f32) {
    let mut planes = 4usize;
    if kind == 10101u32 {
        planes = 1usize;
    } else if kind == 10102u32 || kind == 10106u32 {
        planes = 2usize;
    } else if kind == 10103u32 {
        planes = 3usize;
    }
    let residual = kind == 10106u32 || kind == 10108u32;
    let init_bytes = (10usize * planes).div_ceil(8usize);
    let words_off = 1usize + init_bytes;
    let vec0 = xb0 / 4usize;
    let vec1 = xb1 / 4usize;
    let vec2 = xb2 / 4usize;
    let vec3 = xb3 / 4usize;
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;
    let mut k = 0usize;
    while k < planes {
        let bit = 10usize * k;
        let fword = word_at(w, base + 1usize + bit / 8usize);
        let init_plane = (fword >> u32::cast_from(bit % 8usize)) & 0x3ffu32;
        let plane = base + words_off + 32usize * k;
        let wg = word_at(w, plane + si * 4usize);
        let carry = if si == 0usize {
            init_plane
        } else {
            word_at(w, plane + (si - 1usize) * 4usize) & 0x3ffu32
        };
        let mut lane0 = 0i32;
        let mut lane1 = 0i32;
        let mut lane2 = 0i32;
        let mut lane3 = 0i32;
        let mut q = 0usize;
        while q < 8usize {
            let shift = 28usize - 4usize * q;
            let raw = if q >= 3usize {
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
            #[unroll]
            for jj in 0..4usize {
                let perm_j = jj ^ (perm as usize);
                let v = eq_base_byte(tab, idx * 4usize + perm_j);
                let signed = if ((sgn >> u32::cast_from(jj)) & 1u32) != 0u32 {
                    -v
                } else {
                    v
                };
                lane0 += signed * y[vec0 + q].extract(jj);
                lane1 += signed * y[vec1 + q].extract(jj);
                lane2 += signed * y[vec2 + q].extract(jj);
                lane3 += signed * y[vec3 + q].extract(jj);
            }
            q += 1usize;
        }
        acc0 = acc0 * 2i32 + lane0;
        acc1 = acc1 * 2i32 + lane1;
        acc2 = acc2 * 2i32 + lane2;
        acc3 = acc3 * 2i32 + lane3;
        k += 1usize;
    }
    let scale = eq_scale(word_at(w, base) & 0xFFu32);
    let mut t0 = f32::cast_from(acc0);
    let mut t1 = f32::cast_from(acc1);
    let mut t2 = f32::cast_from(acc2);
    let mut t3 = f32::cast_from(acc3);
    if residual {
        let at = 1usize + init_bytes + 32usize * planes;
        let rel = eq_scale(word_at(w, base + at) & 0xFFu32) * 0.0625f32;
        let mut res0 = 0i32;
        let mut res1 = 0i32;
        let mut res2 = 0i32;
        let mut res3 = 0i32;
        #[unroll]
        for m in 0..32usize {
            let word = word_at(w, base + at + 1usize + 16usize * si + m / 2usize);
            let byte = (word >> u32::cast_from((m % 2usize) * 8usize)) & 0xFFu32;
            let nib = if m % 2usize == 0usize {
                byte & 0xfu32
            } else {
                byte >> 4u32
            };
            let qv = 2i32 * i32::cast_from(nib) - 15i32;
            let qi = m / 4usize;
            let qj = m % 4usize;
            res0 += qv * y[vec0 + qi].extract(qj);
            res1 += qv * y[vec1 + qi].extract(qj);
            res2 += qv * y[vec2 + qi].extract(qj);
            res3 += qv * y[vec3 + qi].extract(qj);
        }
        t0 += rel * f32::cast_from(res0);
        t1 += rel * f32::cast_from(res1);
        t2 += rel * f32::cast_from(res2);
        t3 += rel * f32::cast_from(res3);
    }
    (
        t0 * scale * ys[xb0 / 32usize],
        t1 * scale * ys[xb1 / 32usize],
        t2 * scale * ys[xb2 / 32usize],
        t3 * scale * ys[xb3 / 32usize],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(n: usize, scale: u8, residual_at: Option<usize>) -> Vec<u8> {
        let mut block: Vec<u8> = (0..n).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        block[0] = scale;
        if let Some(at) = residual_at {
            block[at] = 0x30;
        }
        block
    }

    #[test]
    fn eq1_pattern_matches_the_reference() {
        let block = pattern(EQ1_BLOCK_BYTES, 0x38, None);
        let mut out = [0.0f32; QK_EQ];
        dequant_eq1(&block, &mut out);
        assert_eq!(&out[..6], &[-1.0, 3.0, -2.0, 0.0, -3.0, 1.0]);
        assert_eq!(&out[254..], &[-3.0, 1.0]);
    }

    #[test]
    fn eq4_and_the_residual_levels_match_the_reference() {
        let mut out = [0.0f32; QK_EQ];
        dequant_eq2(&pattern(EQ2_BLOCK_BYTES, 0x38, None), &mut out);
        assert_eq!(&out[..6], &[-15.0, -3.0, 6.0, -6.0, -6.0, 2.0]);
        dequant_eq4(&pattern(EQ4_BLOCK_BYTES, 0x38, None), &mut out);
        assert_eq!(&out[..4], &[24.0, 10.0, -44.0, 35.0]);
        dequant_eq6(&pattern(EQ6_BLOCK_BYTES, 0x38, Some(68)), &mut out);
        assert_eq!(&out[..4], &[-14.96875, -2.90625, 6.09375, -5.84375]);
        dequant_eq8(&pattern(EQ8_BLOCK_BYTES, 0x38, Some(134)), &mut out);
        assert_eq!(&out[..2], &[24.15625, 10.46875]);
    }

    #[test]
    fn a_real_eq1_expert_block_decodes() {
        // First block of blk.0.ffn_gate_exps.weight in the EQ1 shard.
        let block = [
            0x72, 0x27, 0x00, 0xbf, 0x2c, 0xa6, 0xdb, 0xe2, 0xba, 0x44, 0x3f, 0x1b, 0x1c, 0x15,
            0x5c, 0xff, 0xea, 0x59, 0x1e, 0xcb, 0x0c, 0x8b, 0xa5, 0x57, 0xf8, 0xde, 0x0d, 0xd7,
            0x73, 0xb8, 0x6b, 0xc2, 0x48, 0xca, 0x95,
        ];
        let mut out = [0.0f32; QK_EQ];
        dequant_eq1(&block, &mut out);
        assert_eq!(
            &out[..8],
            &[160.0, 0.0, 480.0, 160.0, 160.0, -160.0, 160.0, 0.0]
        );
        assert_eq!(&out[254..], &[-320.0, 640.0]);
    }

    #[test]
    fn a_nan_scale_stays_nan() {
        let mut block = [0u8; EQ1_BLOCK_BYTES];
        block[0] = 0x7f;
        let mut out = [0.0f32; QK_EQ];
        dequant_eq1(&block, &mut out);
        assert!(out.iter().all(|v| v.is_nan()));
    }
}
