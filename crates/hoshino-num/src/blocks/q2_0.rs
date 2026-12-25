//! Q2_0: 64 elements in 18 bytes (GGML type 42).
//!
//! Upstream group-64 form of the same 2-bit codec as [`super::pq2_0`]: `d`
//! (f16) | 16 bytes of 2-bit codes, least significant slot first. Element `j`
//! is `(code - 1) * d`. The device dot is the PQ2_0 bit-plane select; only the
//! block size differs (two 32-element slices here, four there).

use crate::floats::f16_at;

pub const Q2_0_BLOCK_BYTES: usize = 18;
pub const QK2_0: usize = 64;
pub const Q2_0_QS_OFF: usize = 2;

pub fn dequant_q2_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q2_0_BLOCK_BYTES && out.len() >= QK2_0);
    let d = f16_at(block, 0);
    for j in 0..QK2_0 {
        let code = i32::from((block[Q2_0_QS_OFF + j / 4] >> ((j % 4) * 2)) & 3);
        out[j] = (code - 1) as f32 * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floats::f32_to_f16;

    #[test]
    fn codes_are_minus_one_through_plus_two() {
        let mut blk = [0u8; Q2_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // slots low to high: 00, 01, 10, 11
        blk[2] = 0b11_10_01_00;
        let mut out = [0.0f32; QK2_0];
        dequant_q2_0(&blk, &mut out);
        assert_eq!(out[0], -0.5);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.5);
        assert_eq!(out[3], 1.0);
    }
}
