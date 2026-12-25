//! P5_1 (TernaryNet fork, GGML type 64): 128 five-level weights in 40 bytes.
//!
//! Codes are `{-2..2}` scaled by an f16 `d` at the end of the block. Each
//! 32-weight chunk is stored as three 5-level digits per byte in two code words
//! (A and B) plus two more digits packed into the 48-bit pair-bit field `H`.
//! The chunk layout and byte-fraction decode are the fork's `p5_1_decode` in
//! `ggml-quants.c`; the byte stores `ceil(q * 128 / 125) << 1` and a fraction
//! `f = 5 * byte & 0xFE; digit = f >> 8; f = f & 0xFF` recovers the digits.
//!
//! Only routed experts use this format; it has no device word here yet.

use crate::floats::f16_at;

/// Weights per P5_1 block.
pub const QK_P5_1: usize = 128;
/// 38 code bytes plus the trailing f16 scale.
pub const P5_1_BLOCK_BYTES: usize = 40;
const P5_1_QS_BYTES: usize = 38;
const P5_1_D_OFF: usize = P5_1_QS_BYTES;

/// The 128 codes (`-2..=2`) of one block, in weight order.
pub fn p5_1_codes(qs: &[u8]) -> [i8; QK_P5_1] {
    let mut q = [0i8; QK_P5_1];
    let mut h: u64 = 0;
    for b in 0..6 {
        h |= (qs[32 + b] as u64) << (8 * b);
    }
    for c in 0..4 {
        let qc = &mut q[32 * c..32 * c + 32];
        for j in 0..4 {
            let a = qs[8 * c + j] as i32;
            let b = qs[8 * c + 4 + j] as i32;
            let mut f = a & 0xFE;
            for n in 0..3 {
                let t = 5 * f;
                qc[4 * n + j] = ((t >> 8) - 2) as i8;
                f = t & 0xFF;
            }
            f = b & 0xFE;
            for n in 0..3 {
                let t = 5 * f;
                qc[12 + 4 * n + j] = ((t >> 8) - 2) as i8;
                f = t & 0xFF;
            }
            f = ((a & 1) | ((b & 1) << 1) | ((((h >> (12 * c + 3 * j)) & 7) as i32) << 2))
                << 3;
            for n in 0..2 {
                let t = 5 * f;
                qc[24 + 4 * n + j] = ((t >> 8) - 2) as i8;
                f = t & 0xFF;
            }
        }
    }
    q
}

/// Dequantize one P5_1 block to 128 f32.
pub fn dequant_p5_1(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= P5_1_BLOCK_BYTES && out.len() >= QK_P5_1);
    let d = f16_at(block, P5_1_D_OFF);
    let q = p5_1_codes(&block[..P5_1_QS_BYTES]);
    for j in 0..QK_P5_1 {
        out[j] = f32::from(q[j]) * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floats::f32_to_f16;

    /// Port of the fork's `p5_1_encode`, so a round trip pins the decoder.
    fn encode(q: &[i8; QK_P5_1]) -> [u8; P5_1_QS_BYTES] {
        let mut qs = [0u8; P5_1_QS_BYTES];
        let mut h: u64 = 0;
        for c in 0..4 {
            let qc = &q[32 * c..32 * c + 32];
            for j in 0..4 {
                let ta = 25 * (qc[j] as i32 + 2)
                    + 5 * (qc[4 + j] as i32 + 2)
                    + (qc[8 + j] as i32 + 2);
                let tb = 25 * (qc[12 + j] as i32 + 2)
                    + 5 * (qc[16 + j] as i32 + 2)
                    + (qc[20 + j] as i32 + 2);
                let p = 5 * (qc[24 + j] as i32 + 2) + (qc[28 + j] as i32 + 2);
                let fa = (ta * 128 + 124) / 125;
                let fb = (tb * 128 + 124) / 125;
                let fp = (p * 32 + 24) / 25;
                qs[8 * c + j] = (fa << 1) as u8 | (fp & 1) as u8;
                qs[8 * c + 4 + j] = (fb << 1) as u8 | ((fp >> 1) & 1) as u8;
                h |= (fp as u64 >> 2) << (12 * c + 3 * j);
            }
        }
        for b in 0..6 {
            qs[32 + b] = (h >> (8 * b)) as u8;
        }
        qs
    }

    #[test]
    fn every_code_round_trips() {
        let mut q = [0i8; QK_P5_1];
        for (i, slot) in q.iter_mut().enumerate() {
            *slot = (i % 5) as i8 - 2;
        }
        let qs = encode(&q);
        assert_eq!(p5_1_codes(&qs), q);
    }

    #[test]
    fn the_scale_is_the_trailing_f16() {
        let mut blk = [0u8; P5_1_BLOCK_BYTES];
        blk[P5_1_D_OFF..P5_1_D_OFF + 2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // All-zero code bytes decode to code -2 everywhere, so the block is
        // -2 * d.
        let mut out = [0.0f32; QK_P5_1];
        dequant_p5_1(&blk, &mut out);
        assert!(out.iter().all(|v| *v == -1.0), "{out:?}");
    }
}