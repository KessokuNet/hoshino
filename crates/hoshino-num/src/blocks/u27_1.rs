//! U27_1 (TernaryNet fork, GGML type 66): 128 weights in {-13..=13} times one
//! fp16 scale, in 80 bytes.
//!
//! Three ternary parts share the scale. A weight is `9a + 3b + c`, and each
//! part is packed as the fork's 28-byte ternary block (`qh` 4-trit bytes, `qs`
//! 5-trit bytes) — the same digit rule as [`super::t3_2`]. Part `a` is `qha`
//! then `qsa`, part `b` is `qsb` then `qhb`, part `c` is `qhc` then `qsc`.
//! Routed experts use this format; it has no device word yet.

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
    (((byte as u32 * POW[n]) & 0xFF) * 3 >> 8) as i32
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
