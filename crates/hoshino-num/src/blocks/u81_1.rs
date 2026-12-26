//! U81_1 (TernaryNet fork, GGML type 68): 128 weights in {-40..=40} times one
//! fp16 scale, in 108 bytes.
//!
//! Four ternary parts share the scale. A weight is `27a + 9b + 3c + e`. Parts
//! `a`, `b` and `c` occupy the first 80 bytes, laid out as a [`super::u27_1`]
//! block (whose code is `9a + 3b + c`), and part `e` follows in `qse` then
//! `qhe`. The last two bytes are padding and never read. The device dot is
//! [`u81_slice_dot`]: the U27 three parts plus `e` as `27a + 9b + 3c + e`.

use cubecl::prelude::*;

use super::u27_1::{ternary_part_dot, unpack_ternary128};
use crate::cube::f16_word_at;
use crate::floats::f16_at;

/// Weights per U81_1 block.
pub const QK_U81_1: usize = 128;
/// Packed bytes per block, including the two-byte pad. `sizeof` is 108.
pub const U81_1_BLOCK_BYTES: usize = 108;

const QHA: usize = 2;
const QSA: usize = 4;
const QSB: usize = 28;
const QHB: usize = 52;
const QHC: usize = 54;
const QSC: usize = 56;
const QSE: usize = 80;
const QHE: usize = 104;

/// One 32-weight slice of a U81_1 block. The two pad bytes are not read.
#[cube]
pub fn u81_slice_dot(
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
    let e = ternary_part_dot(w, base, 104usize, 80usize, si, y, xbase);
    d * f32::cast_from(27i32 * a + 9i32 * b + 3i32 * c + e)
}

/// Dequantize one U81_1 block to 128 f32.
pub fn dequant_u81_1(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= U81_1_BLOCK_BYTES && out.len() >= QK_U81_1);
    let d = f16_at(block, 0);
    let mut a = [0i8; 128];
    let mut b = [0i8; 128];
    let mut c = [0i8; 128];
    let mut e = [0i8; 128];
    unpack_ternary128(&block[QHA..QHA + 2], &block[QSA..QSA + 24], &mut a);
    unpack_ternary128(&block[QHB..QHB + 2], &block[QSB..QSB + 24], &mut b);
    unpack_ternary128(&block[QHC..QHC + 2], &block[QSC..QSC + 24], &mut c);
    unpack_ternary128(&block[QHE..QHE + 2], &block[QSE..QSE + 24], &mut e);
    for i in 0..QK_U81_1 {
        let code = 27 * a[i] as i32 + 9 * b[i] as i32 + 3 * c[i] as i32 + e[i] as i32;
        out[i] = code as f32 * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_with_scale_one() -> [u8; U81_1_BLOCK_BYTES] {
        let mut blk = [0u8; U81_1_BLOCK_BYTES];
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk
    }

    #[test]
    fn zero_bytes_are_code_minus_forty() {
        let blk = block_with_scale_one();
        let mut out = [0.0f32; QK_U81_1];
        dequant_u81_1(&blk, &mut out);
        assert!(out.iter().all(|v| *v == -40.0), "{out:?}");
    }

    #[test]
    fn all_ones_bytes_are_code_plus_forty() {
        let mut blk = block_with_scale_one();
        // Leave the two pad bytes alone; they must not be read.
        for b in &mut blk[2..QHE + 2] {
            *b = 0xFF;
        }
        let mut out = [0.0f32; QK_U81_1];
        dequant_u81_1(&blk, &mut out);
        assert!(out.iter().all(|v| *v == 40.0), "{out:?}");
    }

    #[test]
    fn part_e_is_the_ones_place() {
        // qse[0] flips the same five lanes as a U27 part-a byte, but only by 2
        // (trit -1 -> +1), so those codes go from -40 to -38.
        let mut blk = block_with_scale_one();
        blk[QSE] = 0xFF;
        let mut out = [0.0f32; QK_U81_1];
        dequant_u81_1(&blk, &mut out);
        let flipped = [0usize, 4, 8, 12, 16];
        for i in 0..QK_U81_1 {
            let want = if flipped.contains(&i) { -38.0 } else { -40.0 };
            assert_eq!(out[i], want, "weight {i}");
        }
    }
}
