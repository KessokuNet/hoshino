//! IQ4_NL: 4-bit non-linear codes, 32 weights, one fp16 scale.
//!
//! The n-gram table of a Magnitude Qwen4 is this kind and nothing else. A token
//! reads a handful of rows, so the host oracle is the whole implementation.

use crate::floats::f16_at;

pub const QK4_NL: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// `kvalues_iq4nl` from ggml. The low nibble is the first half of the block.
pub(crate) const VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn dequant_iq4_nl(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..18];
    for j in 0..16 {
        out[j] = d * VALUES[(qs[j] & 0x0f) as usize] as f32;
        out[j + 16] = d * VALUES[(qs[j] >> 4) as usize] as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_unit_scale_reads_the_table() {
        let mut block = [0u8; IQ4_NL_BLOCK_BYTES];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 0x10;
        let mut out = [0.0f32; QK4_NL];
        dequant_iq4_nl(&block, &mut out);
        assert_eq!(out[0], -127.0);
        assert_eq!(out[16], -104.0);
    }
}
