//! NVFP4: 64 elements in 36 bytes (GGML type 40).
//!
//! Four UE4M3 scales, one per 16-element sub-block, then 32 bytes of packed
//! E2M1 nibbles. A byte holds one element in the low nibble and one in the
//! high, eight apart: within a sub-block the low nibbles are elements 0..8 and
//! the high nibbles 8..16.
//!
//! The code table is the doubled E2M1 magnitude and `ue4m3` decodes to half
//! the scale, so the halvings cancel. Both follow llama.cpp's
//! `kvalues_fp4` / `ggml_ue4m3_to_fp32` so a decode is bit-identical.

pub const NVFP4_BLOCK_BYTES: usize = 36;
pub const QK_NVFP4: usize = 64;
pub const QK_NVFP4_SUB: usize = 16;
const N_SUB: usize = QK_NVFP4 / QK_NVFP4_SUB;
const QS_OFF: usize = N_SUB;

/// E2M1 magnitudes doubled, sign in the code's top bit.
const E2M1: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Unsigned E4M3 (bias 7, 3 mantissa bits) halved.
///
/// `0x00` and the all-ones code are zero: the first is the true zero and the
/// second would be NaN, which a scale must never be.
fn ue4m3(byte: u8) -> f32 {
    if byte == 0 || byte == 0x7f {
        return 0.0;
    }
    let exp = i32::from((byte >> 3) & 0xf);
    let man = i32::from(byte & 0x7);
    let raw = if exp == 0 {
        (man as f32) * (2.0f32).powi(-9)
    } else {
        (1.0 + man as f32 / 8.0) * (2.0f32).powi(exp - 7)
    };
    raw * 0.5
}

pub fn dequant_nvfp4(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= NVFP4_BLOCK_BYTES && out.len() >= QK_NVFP4);
    for s in 0..N_SUB {
        let d = ue4m3(block[s]);
        let qs = &block[QS_OFF + s * (QK_NVFP4_SUB / 2)..];
        for j in 0..QK_NVFP4_SUB / 2 {
            out[s * QK_NVFP4_SUB + j] = E2M1[usize::from(qs[j] & 0xf)] * d;
            out[s * QK_NVFP4_SUB + QK_NVFP4_SUB / 2 + j] = E2M1[usize::from(qs[j] >> 4)] * d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ue4m3` values the format can express exactly.
    #[test]
    fn scales_decode_as_e4m3_halved() {
        assert_eq!(ue4m3(0x00), 0.0);
        // exp 7, mantissa 0 -> 1.0, halved
        assert_eq!(ue4m3(0x38), 0.5);
        // exp 8, mantissa 0 -> 2.0, halved
        assert_eq!(ue4m3(0x40), 1.0);
        // exp 7, mantissa 4 -> 1.5, halved
        assert_eq!(ue4m3(0x3c), 0.75);
        // subnormal: mantissa 1 at 2^-9, halved
        assert_eq!(ue4m3(0x01), (2.0f32).powi(-10));
        assert_eq!(ue4m3(0x7f), 0.0);
    }

    #[test]
    fn nibbles_split_into_the_two_halves_of_a_sub_block() {
        let mut blk = [0u8; NVFP4_BLOCK_BYTES];
        // Every sub-block scale 0x40, which decodes to 2.0; the table is the
        // doubled E2M1 so the products are the real values.
        for s in 0..N_SUB {
            blk[s] = 0x40;
        }
        // Sub-block 0: low nibble 3 (E2M1 1.5) at slot 0, high nibble 6 (4.0) at slot 8.
        blk[QS_OFF] = 0x63;
        // Sub-block 1, slot 0: low nibble 0xF (E2M1 -6.0).
        blk[QS_OFF + 8] = 0x0f;
        let mut out = [0.0f32; QK_NVFP4];
        dequant_nvfp4(&blk, &mut out);
        assert_eq!(out[0], 3.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[8], 8.0);
        assert_eq!(out[QK_NVFP4_SUB], -12.0);
        assert_eq!(out[QK_NVFP4_SUB + 8], 0.0);
    }
}
