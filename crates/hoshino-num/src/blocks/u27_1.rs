//! U27_1 (TernaryNet fork, GGML type 66): 128 weights in {-13..=13} times one
//! fp16 scale, in 80 bytes.
//!
//! Three ternary parts share the scale. A weight is `9a + 3b + c`, and each
//! part is packed as the fork's 28-byte ternary block (`qh` 4-trit bytes, `qs`
//! 5-trit bytes) — the same digit rule as [`super::t3_2`]. Part `a` is `qha`
//! then `qsa`, part `b` is `qsb` then `qhb`, part `c` is `qhc` then `qsc`.
//! The device dot is [`u27_slice_dot`]: one 32-weight chunk against one Q8
//! block, the three parts combined as `9a + 3b + c`.

use cubecl::prelude::*;

use crate::cube::{f16_word_at, word_at};
use crate::floats::f16_at;

/// Weights per U27_1 block.
pub const QK_U27_1: usize = 128;
/// Packed bytes per block. `sizeof` is 80, so every block is 4-byte aligned.
pub const U27_1_BLOCK_BYTES: usize = 80;

const QHA: usize = 2;
const QSA: usize = 4;
const QSB: usize = 28;
const QHB: usize = 52;
const QHC: usize = 54;
const QSC: usize = 56;

/// Digit `n` (0..4) of a 3-packed trit byte. Digit 0 is the code `-1`.
#[inline]
fn trit_digit(byte: u8, n: usize) -> i32 {
    const POW: [u32; 5] = [1, 3, 9, 27, 81];
    ((((byte as u32 * POW[n]) & 0xFF) * 3) >> 8) as i32
}

/// The 128 codes (`-1..=1`) of one ternary part, in weight order.
pub(crate) fn unpack_ternary128(qh: &[u8], qs: &[u8], out: &mut [i8]) {
    debug_assert!(qh.len() >= 2 && qs.len() >= 24 && out.len() >= 128);
    for c in 0..4 {
        let qh_b = qh[c / 2];
        let w = &qs[4 * c..4 * c + 4];
        let x0 = qs[16 + 2 * c];
        let x1 = qs[17 + 2 * c];
        let base = 32 * c;
        for i in 0..5 {
            for l in 0..4 {
                out[base + 4 * i + l] = (trit_digit(w[l], i) - 1) as i8;
            }
        }
        for l in 0..4 {
            out[base + 20 + l] = (trit_digit(x0, l) - 1) as i8;
            out[base + 24 + l] = (trit_digit(x1, l) - 1) as i8;
        }
        out[base + 28] = (trit_digit(x0, 4) - 1) as i8;
        out[base + 29] = (trit_digit(x1, 4) - 1) as i8;
        let p = 2 * (c & 1);
        out[base + 30] = (trit_digit(qh_b, p) - 1) as i8;
        out[base + 31] = (trit_digit(qh_b, p + 1) - 1) as i8;
    }
}

/// Digit `n` (0..4) of a 3-packed trit byte, as a code in `-1..=1`.
///
/// The same rule as [`trit_digit`], minus one so a zero byte is code `-1`.
#[cube]
fn trit(byte: u32, n: u32) -> i32 {
    let pow = if n == 0u32 {
        1u32
    } else if n == 1u32 {
        3u32
    } else if n == 2u32 {
        9u32
    } else if n == 3u32 {
        27u32
    } else {
        81u32
    };
    let mixed = (byte * pow) & 0xFFu32;
    i32::cast_from((mixed * 3u32) >> 8u32) - 1i32
}

/// Integer dot of one 32-trit chunk against the Q8 block at `xbase`.
///
/// `w_word` is `qs[4c..4c+4]`. `x0` and `x1` are the two tail bytes. `qh` is
/// the shared byte and `pair` is 0 or 2, the half of it this chunk owns.
#[cube]
pub fn ternary_chunk_dot(
    w_word: u32,
    x0: u32,
    x1: u32,
    qh: u32,
    pair: u32,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
) -> i32 {
    let vec0 = xbase / 4usize;
    let mut acc = 0i32;
    #[unroll]
    for i in 0..5usize {
        let v = y[vec0 + i];
        #[unroll]
        for l in 0..4usize {
            let byte = (w_word >> u32::cast_from(l * 8usize)) & 0xFFu32;
            acc += trit(byte, u32::cast_from(i)) * v.extract(l);
        }
    }
    let v5 = y[vec0 + 5usize];
    #[unroll]
    for l in 0..4usize {
        acc += trit(x0, u32::cast_from(l)) * v5.extract(l);
    }
    let v6 = y[vec0 + 6usize];
    #[unroll]
    for l in 0..4usize {
        acc += trit(x1, u32::cast_from(l)) * v6.extract(l);
    }
    let v7 = y[vec0 + 7usize];
    acc += trit(x0, 4u32) * v7.extract(0usize);
    acc += trit(x1, 4u32) * v7.extract(1usize);
    acc += trit(qh, pair) * v7.extract(2usize);
    acc += trit(qh, pair + 1u32) * v7.extract(3usize);
    acc
}

/// Chunk `si` of the part whose `qh` and `qs` sit at those byte offsets.
#[cube]
pub fn ternary_part_dot(
    w: &[u32],
    base: usize,
    qh_off: usize,
    qs_off: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
) -> i32 {
    let qh_at = base + qh_off + si / 2usize;
    let qh_word = word_at(w, qh_at - qh_at % 4usize);
    let qh = (qh_word >> u32::cast_from((qh_at % 4usize) * 8usize)) & 0xFFu32;
    let pair = u32::cast_from((si % 2usize) * 2usize);
    let w_word = word_at(w, base + qs_off + si * 4usize);
    let x_word = word_at(w, base + qs_off + 16usize + si * 2usize);
    ternary_chunk_dot(
        w_word,
        x_word & 0xFFu32,
        (x_word >> 8u32) & 0xFFu32,
        qh,
        pair,
        y,
        xbase,
    )
}

/// One 32-weight slice of a U27_1 block: `d * (9a + 3b + c)` against Q8.
///
/// The activation scale is the caller's; this is only the weight side.
#[cube]
pub fn u27_slice_dot(
    w: &[u32],
    base: usize,
    si: usize,
    y: &[Vector<i32, Const<4>>],
    xbase: usize,
) -> f32 {
    let d = f16_word_at(w, base);
    let a = ternary_part_dot(w, base, 2usize, 4usize, si, y, xbase);
    let b = ternary_part_dot(w, base, 52usize, 28usize, si, y, xbase);
    let c = ternary_part_dot(w, base, 54usize, 56usize, si, y, xbase);
    d * f32::cast_from(9i32 * a + 3i32 * b + c)
}

/// Dequantize one U27_1 block to 128 f32.
pub fn dequant_u27_1(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= U27_1_BLOCK_BYTES && out.len() >= QK_U27_1);
    let d = f16_at(block, 0);
    let mut a = [0i8; 128];
    let mut b = [0i8; 128];
    let mut c = [0i8; 128];
    unpack_ternary128(&block[QHA..QHA + 2], &block[QSA..QSA + 24], &mut a);
    unpack_ternary128(&block[QHB..QHB + 2], &block[QSB..QSB + 24], &mut b);
    unpack_ternary128(&block[QHC..QHC + 2], &block[QSC..QSC + 24], &mut c);
    for i in 0..QK_U27_1 {
        let code = 9 * a[i] as i32 + 3 * b[i] as i32 + c[i] as i32;
        out[i] = code as f32 * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_with_scale_one() -> [u8; U27_1_BLOCK_BYTES] {
        let mut blk = [0u8; U27_1_BLOCK_BYTES];
        // fp16 1.0
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk
    }

    #[test]
    fn zero_bytes_are_code_minus_thirteen() {
        let blk = block_with_scale_one();
        let mut out = [0.0f32; QK_U27_1];
        dequant_u27_1(&blk, &mut out);
        assert!(out.iter().all(|v| *v == -13.0), "{out:?}");
    }

    #[test]
    fn all_ones_bytes_are_code_plus_thirteen() {
        let mut blk = block_with_scale_one();
        for b in &mut blk[2..] {
            *b = 0xFF;
        }
        let mut out = [0.0f32; QK_U27_1];
        dequant_u27_1(&blk, &mut out);
        assert!(out.iter().all(|v| *v == 13.0), "{out:?}");
    }

    #[test]
    fn one_part_a_byte_only_moves_its_lanes() {
        // qsa[0] is chunk 0, lane 0, digits 0..4: weights 0, 4, 8, 12, 16.
        // Those trits flip from -1 to +1, so the code goes from -13 to 5.
        let mut blk = block_with_scale_one();
        blk[QSA] = 0xFF;
        let mut out = [0.0f32; QK_U27_1];
        dequant_u27_1(&blk, &mut out);
        let flipped = [0usize, 4, 8, 12, 16];
        for i in 0..QK_U27_1 {
            let want = if flipped.contains(&i) { 5.0 } else { -13.0 };
            assert_eq!(out[i], want, "weight {i}");
        }
    }
}
