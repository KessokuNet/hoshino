//! IQ2/IQ3/IQ1/IQ4 family codecs from llama.cpp's `ggml-quants.c`.
//!
//! The grids are read-only tables shipped from `ggml-common.h`; the decode
//! follows the reference dequantizers element for element so the fused matvec
//! and the host oracle agree exactly.

use crate::floats::f16_at;

use super::iq4_nl::VALUES;

include!("iq_tables.inc");

pub const QK_IQ: usize = 256;

pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const IQ2_XS_BLOCK_BYTES: usize = 74;
pub const IQ2_S_BLOCK_BYTES: usize = 82;
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;
pub const IQ3_S_BLOCK_BYTES: usize = 110;
pub const IQ1_S_BLOCK_BYTES: usize = 50;
pub const IQ1_M_BLOCK_BYTES: usize = 56;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

#[inline]
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn grid64(v: u64, j: usize) -> f32 {
    ((v >> (8 * j)) & 0xff) as f32
}

#[inline]
fn grid32(v: u32, j: usize) -> f32 {
    ((v >> (8 * j)) & 0xff) as f32
}

#[inline]
fn sign(by: u8, bit: usize) -> f32 {
    if by & kmask_iq2xs[bit] != 0 {
        -1.0
    } else {
        1.0
    }
}

pub fn dequant_iq2_xxs(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 64];
    for ib in 0..8usize {
        let a0 = u32_at(qs, 8 * ib);
        let a1 = u32_at(qs, 8 * ib + 4);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4usize {
            let idx = ((a0 >> (8 * l)) & 0xff) as usize;
            let signs = ksigns_iq2xs[((a1 >> (7 * l)) & 127) as usize];
            let g = iq2xxs_grid[idx];
            for j in 0..8usize {
                out[ib * 32 + l * 8 + j] = db * grid64(g, j) * sign(signs, j);
            }
        }
    }
}

pub fn dequant_iq2_xs(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 64];
    let scales = &block[66..74];
    for ib in 0..8usize {
        let db0 = d * (0.5 + (scales[ib] & 0x0f) as f32) * 0.25;
        let db1 = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
        for l in 0..4usize {
            let q = u16_at(qs, 8 * ib + 2 * l);
            let idx = (q & 511) as usize;
            let signs = ksigns_iq2xs[(q >> 9) as usize];
            let g = iq2xs_grid[idx];
            let db = if l < 2 { db0 } else { db1 };
            for j in 0..8usize {
                out[ib * 32 + l * 8 + j] = db * grid64(g, j) * sign(signs, j);
            }
        }
    }
}

pub fn dequant_iq2_s(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 64];
    let qh = &block[66..74];
    let scales = &block[74..82];
    for ib in 0..8usize {
        let db0 = d * (0.5 + (scales[ib] & 0x0f) as f32) * 0.25;
        let db1 = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
        for l in 0..4usize {
            let idx = (qs[4 * ib + l] as u32 | (((qh[ib] as u32) << (8 - 2 * l)) & 0x300)) as usize;
            let signs = qs[32 + 4 * ib + l];
            let g = iq2s_grid[idx];
            let db = if l < 2 { db0 } else { db1 };
            for j in 0..8usize {
                out[ib * 32 + l * 8 + j] = db * grid64(g, j) * sign(signs, j);
            }
        }
    }
}

pub fn dequant_iq3_xxs(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 96];
    let scales = &block[2 + 64..2 + 96];
    for ib in 0..8usize {
        let aux = u32_at(scales, 4 * ib);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4usize {
            let signs = ksigns_iq2xs[((aux >> (7 * l)) & 127) as usize];
            let g1 = iq3xxs_grid[qs[8 * ib + 2 * l] as usize];
            let g2 = iq3xxs_grid[qs[8 * ib + 2 * l + 1] as usize];
            for j in 0..4usize {
                out[ib * 32 + l * 8 + j] = db * grid32(g1, j) * sign(signs, j);
                out[ib * 32 + l * 8 + 4 + j] = db * grid32(g2, j) * sign(signs, 4 + j);
            }
        }
    }
}

pub fn dequant_iq3_s(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 64];
    let qh = &block[66..74];
    let signs = &block[74..74 + 32];
    let scales = &block[106..110];
    let mut qsi = 0usize;
    let mut signi = 0usize;
    let mut qhi = 0usize;
    for ib in (0..8usize).step_by(2) {
        let db1 = d * (1.0 + 2.0 * (scales[ib / 2] & 0x0f) as f32);
        let db2 = d * (1.0 + 2.0 * (scales[ib / 2] >> 4) as f32);
        for which in 0..2usize {
            let db = if which == 0 { db1 } else { db2 };
            let h = qh[qhi + which] as u32;
            for l in 0..4usize {
                let i1 = (qs[qsi + 2 * l] as u32 | ((h << (8 - 2 * l)) & 256)) as usize;
                let i2 = (qs[qsi + 2 * l + 1] as u32 | ((h << (7 - 2 * l)) & 256)) as usize;
                let g1 = iq3s_grid[i1];
                let g2 = iq3s_grid[i2];
                let mask = signs[signi + l];
                let base = (ib + which) * 32 + l * 8;
                for j in 0..4usize {
                    out[base + j] = db * grid32(g1, j) * sign(mask, j);
                    out[base + 4 + j] = db * grid32(g2, j) * sign(mask, 4 + j);
                }
            }
            qsi += 8;
            signi += 4;
        }
        qhi += 2;
    }
}

pub fn dequant_iq1_s(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let qs = &block[2..2 + 32];
    let qh = &block[34..50];
    for ib in 0..8usize {
        let h = u16_at(qh, 2 * ib);
        let dl = d * (2.0 * ((h >> 12) & 7) as f32 + 1.0);
        let delta = if h & 0x8000 != 0 { -0.125 } else { 0.125 };
        for l in 0..4usize {
            let idx = (qs[4 * ib + l] as u32 | ((((h >> (3 * l)) & 7) as u32) << 8)) as usize;
            let g = iq1s_grid[idx];
            for j in 0..8usize {
                let v = ((g >> (8 * j)) & 0xff) as u8 as i8 as f32;
                out[ib * 32 + l * 8 + j] = dl * (v + delta);
            }
        }
    }
}

pub fn dequant_iq1_m(block: &[u8], out: &mut [f32]) {
    let qs = &block[0..32];
    let qh = &block[32..48];
    let sc = &block[48..56];
    let sc0 = u16::from_le_bytes([sc[0], sc[1]]);
    let sc1 = u16::from_le_bytes([sc[2], sc[3]]);
    let sc2 = u16::from_le_bytes([sc[4], sc[5]]);
    let sc3 = u16::from_le_bytes([sc[6], sc[7]]);
    let bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
    let d = f16_at(&bits.to_le_bytes(), 0);
    for ib in 0..8usize {
        let s = u16::from_le_bytes([sc[2 * (ib / 2)], sc[2 * (ib / 2) + 1]]) as u32;
        let sh = 6 * (ib % 2);
        let dl1 = d * (2.0 * ((s >> sh) & 7) as f32 + 1.0);
        let dl2 = d * (2.0 * ((s >> (sh + 3)) & 7) as f32 + 1.0);
        let h0 = qh[2 * ib];
        let h1 = qh[2 * ib + 1];
        let idx = [
            qs[4 * ib] as u32 | (((h0 as u32) << 8) & 0x700),
            qs[4 * ib + 1] as u32 | (((h0 as u32) << 4) & 0x700),
            qs[4 * ib + 2] as u32 | (((h1 as u32) << 8) & 0x700),
            qs[4 * ib + 3] as u32 | (((h1 as u32) << 4) & 0x700),
        ];
        let delta = [
            if h0 & 0x08 != 0 { -0.125 } else { 0.125 },
            if h0 & 0x80 != 0 { -0.125 } else { 0.125 },
            if h1 & 0x08 != 0 { -0.125 } else { 0.125 },
            if h1 & 0x80 != 0 { -0.125 } else { 0.125 },
        ];
        let g = [
            iq1s_grid[idx[0] as usize],
            iq1s_grid[idx[1] as usize],
            iq1s_grid[idx[2] as usize],
            iq1s_grid[idx[3] as usize],
        ];
        for l in 0..4usize {
            let dl = if l < 2 { dl1 } else { dl2 };
            for j in 0..8usize {
                let v = ((g[l] >> (8 * j)) & 0xff) as u8 as i8 as f32;
                out[ib * 32 + l * 8 + j] = dl * (v + delta[l]);
            }
        }
    }
}

pub fn dequant_iq4_xs(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let scales_h = u16_at(block, 2);
    let scales_l = &block[4..8];
    let qs = &block[8..8 + 128];
    for ib in 0..8usize {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32
            | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16usize {
            let b = qs[16 * ib + j];
            out[ib * 32 + j] = dl * VALUES[(b & 0x0f) as usize] as f32;
            out[ib * 32 + 16 + j] = dl * VALUES[(b >> 4) as usize] as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floats::f32_to_f16;

    fn scale_block(bytes: &mut [u8], d: f32) {
        bytes[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    }

    #[test]
    fn iq2_xxs_zero_codes_are_the_grid_zero() {
        let mut b = [0u8; IQ2_XXS_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        let mut out = [0.0f32; 256];
        dequant_iq2_xxs(&b, &mut out);
        assert!(out.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn iq2_xs_reads_the_grid_and_scale_nibble() {
        let mut b = [0u8; IQ2_XS_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        b[66] = 4;
        let mut out = [0.0f32; 256];
        dequant_iq2_xs(&b, &mut out);
        // db0 = d * (0.5 + 4) * 0.5 ... the reference multiplies by 0.25.
        let db = 1.0 * (0.5 + 4.0) * 0.25;
        assert!((out[0] - db * 8.0).abs() < 1e-6);
        assert!((out[32] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn iq2_s_reads_qh_high_bits() {
        let mut b = [0u8; IQ2_S_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        b[66] = 3;
        let mut out = [0.0f32; 256];
        dequant_iq2_s(&b, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq3_xxs_zero_codes_are_the_grid_zero() {
        let mut b = [0u8; IQ3_XXS_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        let mut out = [0.0f32; 256];
        dequant_iq3_xxs(&b, &mut out);
        assert!(out.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn iq3_s_scales_each_half_block() {
        let mut b = [0u8; IQ3_S_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        b[106] = 3;
        let mut out = [0.0f32; 256];
        dequant_iq3_s(&b, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out[0] > 0.0);
    }

    #[test]
    fn iq1_s_adds_the_grid_delta() {
        let mut b = [0u8; IQ1_S_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        let mut out = [0.0f32; 256];
        dequant_iq1_s(&b, &mut out);
        // iq1s_grid[0] is all -1, so every value is dl * (-1 + 0.125).
        assert!(out.iter().all(|&v| (v + 0.875).abs() < 1e-6));
    }

    #[test]
    fn iq4_xs_scales_and_values() {
        let mut b = [0u8; IQ4_XS_BLOCK_BYTES];
        scale_block(&mut b, 1.0);
        b[4] = 0x10; // ls = 16 for even ib, 0 for odd
        let mut out = [0.0f32; 256];
        dequant_iq4_xs(&b, &mut out);
        // b[4] = 0x10 gives ib=0 ls=0 (dl=-32) and ib=1 ls=1 (dl=-31).
        assert!((out[0] - (-32.0 * -127.0)).abs() < 1e-6);
        assert!((out[32] - (-31.0 * -127.0)).abs() < 1e-6);
        let mut b2 = [0u8; IQ4_XS_BLOCK_BYTES];
        scale_block(&mut b2, 1.0);
        b2[2] = 2; // scales_h low pair -> 2 << 4
        b2[4] = 0x02; // scales_l low nibble -> ls = 34, dl = 2
        b2[8] = 0x01;
        dequant_iq4_xs(&b2, &mut out);
        assert!((out[0] - 2.0 * (-104.0)).abs() < 1e-6);
    }
}
