//! Magnitude Elastic trellis blocks (EQ1, EQ2, EQ4, EQ6, EQ8).
//!
//! A block holds 256 weights. The stored value is one unsigned E4M3 scale,
//! the packed 10-bit trellis state, then one 32-byte plane per level. EQ6 and
//! EQ8 append a second scale, at 1/16 of the first, and 128 bytes of 4-bit
//! residuals. The Hadamard sign mask is not in the block: this is the value
//! the reference decode returns.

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
    let init_bytes = (10 * planes + 7) / 8;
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
