//! PQ2_0M: 128 elements in 36 bytes (GGML type 145). KV cache only.
//!
//! Prism's range-scaled 2-bit block. Layout: `d` (f16) | `m` (f16) | 32 bytes
//! of 2-bit codes, four per byte, least significant slot first. Element `j` is
//! `m + code * d` after both halves are widened. The four codes cover the closed
//! range from `m` to `m + 3d`, with `d = (max - min) / 3` and `m = min`.
//!
//! This is not a weight format. A matvec never sees it: the prefix cache
//! quantizes full-attention KV on the host and dequantizes back to f32 before
//! the next launch. Recurrent state is not this codec. One extra f16 over PQ2_0
//! (34 → 36 bytes), not an extra 16 bytes.
//!
//! No device word yet. Nothing on the GPU reads the packed cache.

use crate::floats::{f16_at, f16_to_f32, f32_to_f16};

pub const PQ2_0M_BLOCK_BYTES: usize = 36;
pub const QK_PQ2_0M: usize = 128;
pub const PQ2_0M_QS_OFF: usize = 4;

pub fn dequant_pq2_0m(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= PQ2_0M_BLOCK_BYTES && out.len() >= QK_PQ2_0M);
    let d = f16_at(block, 0);
    let m = f16_at(block, 2);
    for j in 0..QK_PQ2_0M {
        let code = u32::from((block[PQ2_0M_QS_OFF + j / 4] >> ((j % 4) * 2)) & 3);
        out[j] = m + code as f32 * d;
    }
}

/// Pack `src` (a multiple of 128) as PQ2_0M.
///
/// Scales are stored as f16 first, then codes are chosen against those widened
/// values, so a dequant uses the same `d` and `m` the codes were rounded to.
pub fn quantize_pq2_0m(src: &[f32]) -> Result<Vec<u8>, String> {
    if !src.len().is_multiple_of(QK_PQ2_0M) {
        return Err(format!(
            "pq2_0m length {} is not a multiple of {QK_PQ2_0M}",
            src.len()
        ));
    }
    let mut out = vec![0u8; src.len() / QK_PQ2_0M * PQ2_0M_BLOCK_BYTES];
    for (i, block) in src.chunks_exact(QK_PQ2_0M).enumerate() {
        let mut min = f32::MAX;
        let mut max = f32::MIN;
        for &v in block {
            min = min.min(v);
            max = max.max(v);
        }
        let d_bits = f32_to_f16((max - min) / 3.0);
        let m_bits = f32_to_f16(min);
        let d = f16_to_f32(d_bits);
        let m = f16_to_f32(m_bits);
        let base = i * PQ2_0M_BLOCK_BYTES;
        out[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
        out[base + 2..base + 4].copy_from_slice(&m_bits.to_le_bytes());
        if d == 0.0 {
            continue;
        }
        let id = 1.0 / d;
        for (j, &v) in block.iter().enumerate() {
            let qf = ((v - m) * id).round();
            let q = if qf <= 0.0 {
                0u8
            } else if qf >= 3.0 {
                3
            } else {
                qf as u8
            };
            out[base + PQ2_0M_QS_OFF + j / 4] |= q << ((j % 4) * 2);
        }
    }
    Ok(out)
}

/// Dequantize a packed PQ2_0M row of `n` elements.
pub fn dequant_pq2_0m_row(bytes: &[u8], n: usize) -> Result<Vec<f32>, String> {
    if !n.is_multiple_of(QK_PQ2_0M) {
        return Err(format!(
            "pq2_0m length {n} is not a multiple of {QK_PQ2_0M}"
        ));
    }
    let need = n / QK_PQ2_0M * PQ2_0M_BLOCK_BYTES;
    if bytes.len() < need {
        return Err(format!(
            "pq2_0m row needs {need} bytes, got {}",
            bytes.len()
        ));
    }
    let mut out = vec![0.0f32; n];
    for (i, c) in bytes[..need].chunks_exact(PQ2_0M_BLOCK_BYTES).enumerate() {
        dequant_pq2_0m(c, &mut out[i * QK_PQ2_0M..(i + 1) * QK_PQ2_0M]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_block_matches_the_range_scale() {
        // d = 0.5, m = -1, codes 0,1,2,3 in every byte: -1, -0.5, 0, 0.5.
        let mut block = [0u8; PQ2_0M_BLOCK_BYTES];
        block[..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        block[PQ2_0M_QS_OFF..].fill(0b11_10_01_00);
        let mut y = [0.0f32; QK_PQ2_0M];
        dequant_pq2_0m(&block, &mut y);
        assert_eq!(y[..4], [-1.0, -0.5, 0.0, 0.5]);
        assert_eq!(y[124..], [-1.0, -0.5, 0.0, 0.5]);
    }

    #[test]
    fn exact_levels_round_trip() {
        let m = -1.0f32;
        let d = 0.5f32;
        let src: Vec<f32> = (0..256).map(|i| m + (i % 4) as f32 * d).collect();
        let packed = quantize_pq2_0m(&src).unwrap();
        assert_eq!(packed.len(), 2 * PQ2_0M_BLOCK_BYTES);
        let back = dequant_pq2_0m_row(&packed, src.len()).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn constant_block_is_the_minimum() {
        let src = vec![1.25f32; 128];
        let packed = quantize_pq2_0m(&src).unwrap();
        let back = dequant_pq2_0m_row(&packed, 128).unwrap();
        let m = f16_to_f32(f32_to_f16(1.25));
        assert!(back.iter().all(|v| *v == m));
    }
}
