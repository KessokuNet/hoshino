//! T3_2 (TernaryNet fork, GGML type 67): 512 ternary weights in 108 bytes.
//!
//! Four sub-blocks of 128 weights; sub-block `s` carries a scale-grid code
//! `k[s]` into the fixed 256-entry table [`t3_2_grid`] (there is no stored
//! scale) and its trits split across 4-trit (qh) and 5-trit (qs) bytes, laid
//! out exactly as the fork's `block_t3_2` in `ggml-common.h`.
//!
//! The grid is `0` at index 0 and `2^((k - 328) / 32)` otherwise, which is the
//! fork's literal table bit for bit (checked against `ggml-quants.c`), so the
//! table is generated rather than copied.
//!
//! The device dot is [`t3_slice_dot`]. A slice is one 32-weight chunk of one
//! sub-block, scaled by that sub-block's grid entry.

use cubecl::prelude::*;

use super::u27_1::ternary_part_dot;
use crate::cube::word_at;

/// Weights per T3_2 block.
pub const QK_T3_2: usize = 512;
pub const T3_2_BLOCK_BYTES: usize = 108;

/// Bytes of one sub-block's qs: 24, after the 4-byte grid-code header.
const T3_2_QS_OFF: usize = 12;
const T3_2_QH_OFF: usize = 4;

/// `D[k] = 2^((k - 328) / 32)` for `k > 0`, and `D[0] = 0`.
pub fn t3_2_grid(k: usize) -> f32 {
    if k == 0 {
        0.0
    } else {
        (2.0f32).powf((k as f32 - 328.0) / 32.0)
    }
}

/// Digit `n` (0..4) of a 3-packed trit byte.
#[inline]
fn trit_digit(byte: u8, n: usize) -> i32 {
    const POW: [u32; 5] = [1, 3, 9, 27, 81];
    ((((byte as u32 * POW[n]) & 0xFF) * 3) >> 8) as i32
}

/// The 32 codes (-1..=1) of chunk `c` in sub-block `s`, in weight order.
fn unpack_chunk(block: &[u8], s: usize, c: usize, q: &mut [i8; 32]) {
    let qs = &block[T3_2_QS_OFF + 24 * s..T3_2_QS_OFF + 24 * (s + 1)];
    let qh = block[T3_2_QH_OFF + 2 * s + c / 2];
    let w = &qs[4 * c..4 * c + 4];
    let x0 = qs[16 + 2 * c];
    let x1 = qs[17 + 2 * c];
    for i in 0..5 {
        for l in 0..4 {
            q[4 * i + l] = (trit_digit(w[l], i) - 1) as i8;
        }
    }
    for l in 0..4 {
        q[20 + l] = (trit_digit(x0, l) - 1) as i8;
        q[24 + l] = (trit_digit(x1, l) - 1) as i8;
    }
    q[28] = (trit_digit(x0, 4) - 1) as i8;
    q[29] = (trit_digit(x1, 4) - 1) as i8;
    let p = 2 * (c & 1);
    q[30] = (trit_digit(qh, p) - 1) as i8;
    q[31] = (trit_digit(qh, p + 1) - 1) as i8;
}

/// `D[k] = 2^((k - 328) / 32)` for `k > 0`, and `D[0] = 0`.
#[cube]
fn t3_grid(k: u32) -> f32 {
    if k == 0u32 {
        0.0f32
    } else {
        f32::powf(2.0f32, (f32::cast_from(k) - 328.0f32) / 32.0f32)
    }
}

/// One 32-weight slice of a T3_2 block. `si` counts chunks across the four
/// sub-blocks, so 0..16 covers the 512 weights.
#[cube]
pub fn t3_slice_dot(
    w: &[u32],
    base: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
) -> f32 {
    let sub = si / 4usize;
    let code_at = base + sub;
    let code_word = word_at(w, code_at - code_at % 4usize);
    let k = (code_word >> u32::cast_from((code_at % 4usize) * 8usize)) & 0xFFu32;
    let dot = ternary_part_dot(
        w,
        base,
        4usize + 2usize * sub,
        12usize + 24usize * sub,
        si % 4usize,
        y,
        xbase,
    );
    t3_grid(k) * f32::cast_from(dot)
}

/// Dequantize one T3_2 block to 512 f32.
pub fn dequant_t3_2(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= T3_2_BLOCK_BYTES && out.len() >= QK_T3_2);
    for s in 0..4 {
        let d = t3_2_grid(block[s] as usize);
        for c in 0..4 {
            let mut q = [0i8; 32];
            unpack_chunk(block, s, c, &mut q);
            let base = 128 * s + 32 * c;
            for r in 0..32 {
                out[base + r] = f32::from(q[r]) * d;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_endpoints_are_the_scale_sweep() {
        assert_eq!(t3_2_grid(0), 0.0);
        // 2^((0-328)/32) and 2^((255-328)/32) are the table's ends.
        assert_eq!(t3_2_grid(1), (2.0f32).powf(-327.0 / 32.0));
        assert_eq!(t3_2_grid(255), (2.0f32).powf(-73.0 / 32.0));
    }

    #[test]
    fn a_zero_scale_zeroes_the_block() {
        let mut blk = [0u8; T3_2_BLOCK_BYTES];
        for s in 0..4 {
            blk[s] = 0;
            for b in &mut blk[T3_2_QS_OFF + 24 * s..T3_2_QS_OFF + 24 * (s + 1)] {
                *b = 0xFF;
            }
        }
        let mut out = [1.0f32; QK_T3_2];
        dequant_t3_2(&blk, &mut out);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn an_all_ones_trit_byte_decodes_to_plus_one() {
        // A 0xFF trit byte stores the largest q (≈255) in every digit, which
        // the fork's `((b * 3^n) & 0xFF) * 3 >> 8` maps to digit 2 (code +1).
        for n in 0..5 {
            assert_eq!(trit_digit(0xFF, n), 2, "digit {n}");
        }
        let mut blk = [0u8; T3_2_BLOCK_BYTES];
        blk[0] = 255;
        for b in &mut blk[T3_2_QS_OFF..T3_2_QS_OFF + 24] {
            *b = 0xFF;
        }
        for b in &mut blk[T3_2_QH_OFF..T3_2_QH_OFF + 2] {
            *b = 0xFF;
        }
        let mut out = [0.0f32; QK_T3_2];
        dequant_t3_2(&blk, &mut out);
        let d = t3_2_grid(255);
        assert!(out[..128].iter().all(|v| *v == d), "{out:?}");
    }
}
