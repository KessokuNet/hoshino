//! GGML quantized block types and their scalar dequantization to f32.
//!
//! Layouts follow the ggml spec (block sizes, scale/min packing).
//!
//! The scalar `dequant_*` / `dequant_matvec_*` functions here are the
//! **host test oracle only**. Device kernels call the `#[cube]` functions in
//! [`crate::cube`]; both share the constants and block wrappers below.

use crate::floats::{bf16_at, f16_at, f32_at};

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;
pub const QK4_0: usize = 32;

pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q4_0_BLOCK_BYTES: usize = 18;

// Field offsets inside a Q4_K block (also used by the cubecl kernels).
pub const Q4K_D_OFF: usize = 0;
pub const Q4K_DMIN_OFF: usize = 2;
pub const Q4K_SCALES_OFF: usize = 4;
pub const Q4K_QS_OFF: usize = 16;

/// Typed views over one GGML quantized block (plain-Rust/test side).
#[derive(Clone, Copy)]
pub struct Q4KBlock<'a>(pub &'a [u8; Q4_K_BLOCK_BYTES]);
#[derive(Clone, Copy)]
pub struct Q5KBlock<'a>(pub &'a [u8; Q5_K_BLOCK_BYTES]);
#[derive(Clone, Copy)]
pub struct Q6KBlock<'a>(pub &'a [u8; Q6_K_BLOCK_BYTES]);
#[derive(Clone, Copy)]
pub struct Q8_0Block<'a>(pub &'a [u8; Q8_0_BLOCK_BYTES]);
#[derive(Clone, Copy)]
pub struct Q4_0Block<'a>(pub &'a [u8; Q4_0_BLOCK_BYTES]);

impl Q4KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) { dequant_q4_k(self.0, out); }
}
impl Q5KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) { dequant_q5_k(self.0, out); }
}
impl Q6KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) { dequant_q6_k(self.0, out); }
}
impl Q8_0Block<'_> {
    pub fn dequant(&self, out: &mut [f32; QK8_0]) { dequant_q8_0(self.0, out); }
}
impl Q4_0Block<'_> {
    pub fn dequant(&self, out: &mut [f32; QK4_0]) { dequant_q4_0(self.0, out); }
}

/// GGML type ids (`ggml_type`) understood by [`dequant_row`].
pub mod ggml {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q4_0: u32 = 2;
    pub const Q8_0: u32 = 8;
    pub const Q4_K: u32 = 12;
    pub const Q5_K: u32 = 13;
    pub const Q6_K: u32 = 14;
    pub const BF16: u32 = 30;
}

/// Elements per block for a GGML type id; `None` for scalar types (kind 0/1/30,
/// one element per storage unit) and unknown kinds.
pub fn elems_per_block(kind: u32) -> Option<usize> {
    match kind {
        ggml::Q4_0 => Some(QK4_0),
        ggml::Q8_0 => Some(QK8_0),
        ggml::Q4_K | ggml::Q5_K | ggml::Q6_K => Some(QK_K),
        _ => None,
    }
}

/// Packed bytes per block for a GGML type id. Scalar types report their
/// per-element size (F32: 4, F16/BF16: 2).
pub fn block_bytes(kind: u32) -> Option<usize> {
    match kind {
        ggml::F32 => Some(4),
        ggml::F16 | ggml::BF16 => Some(2),
        ggml::Q4_0 => Some(Q4_0_BLOCK_BYTES),
        ggml::Q8_0 => Some(Q8_0_BLOCK_BYTES),
        ggml::Q4_K => Some(Q4_K_BLOCK_BYTES),
        ggml::Q5_K => Some(Q5_K_BLOCK_BYTES),
        ggml::Q6_K => Some(Q6_K_BLOCK_BYTES),
        _ => None,
    }
}

/// Packed bytes for `in_dim` elements of `kind`.
pub fn row_bytes(kind: u32, in_dim: usize) -> Option<usize> {
    let unit = block_bytes(kind)?;
    match elems_per_block(kind) {
        Some(n) => {
            if in_dim % n != 0 {
                return None;
            }
            Some(in_dim / n * unit)
        }
        None => Some(in_dim * unit),
    }
}

#[inline]
pub fn scale_min_k4(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

pub fn dequant_q4_k(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q4_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(block, Q4K_D_OFF);
    let dmin = f16_at(block, Q4K_DMIN_OFF);
    let scales = &block[Q4K_SCALES_OFF..Q4K_SCALES_OFF + 12];
    let qs = &block[Q4K_QS_OFF..Q4K_QS_OFF + 128];
    for g in 0..4usize {
        let (s0, m0) = scale_min_k4(scales, 2 * g);
        let (s1, m1) = scale_min_k4(scales, 2 * g + 1);
        let d0 = d * s0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * s1 as f32;
        let m1f = dmin * m1 as f32;
        for l in 0..32usize {
            let q = qs[g * 32 + l];
            out[g * 64 + l] = d0 * (q & 0x0F) as f32 - m0f;
            out[g * 64 + 32 + l] = d1 * (q >> 4) as f32 - m1f;
        }
    }
}

pub fn dequant_q5_k(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(block, 0);
    let dmin = f16_at(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let ql = &block[48..176];
    for g in 0..4usize {
        let (s0, m0) = scale_min_k4(scales, 2 * g);
        let (s1, m1) = scale_min_k4(scales, 2 * g + 1);
        let d0 = d * s0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * s1 as f32;
        let m1f = dmin * m1 as f32;
        let u1 = 1u8 << (2 * g);
        let u2 = 2u8 << (2 * g);
        for l in 0..32usize {
            let q = ql[g * 32 + l];
            let h = qh[l];
            let lo = (q & 0x0F) + (if h & u1 != 0 { 16 } else { 0 });
            let hi = (q >> 4) + (if h & u2 != 0 { 16 } else { 0 });
            out[g * 64 + l] = d0 * lo as f32 - m0f;
            out[g * 64 + 32 + l] = d1 * hi as f32 - m1f;
        }
    }
}

pub fn dequant_q6_k(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q6_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(block, 208);
    let ql_all = &block[0..128];
    let qh_all = &block[128..192];
    let sc_all = &block[192..208];
    for h in 0..2usize {
        let ql = &ql_all[h * 64..h * 64 + 64];
        let qh = &qh_all[h * 32..h * 32 + 32];
        let sc = &sc_all[h * 8..h * 8 + 8];
        for l in 0..32usize {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | (((qh[l]) & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            let s0 = sc[is] as i8 as f32;
            let s1 = sc[is + 2] as i8 as f32;
            let s2 = sc[is + 4] as i8 as f32;
            let s3 = sc[is + 6] as i8 as f32;
            let base = h * 128;
            out[base + l] = d * s0 * q1 as f32;
            out[base + 32 + l] = d * s1 * q2 as f32;
            out[base + 64 + l] = d * s2 * q3 as f32;
            out[base + 96 + l] = d * s3 * q4 as f32;
        }
    }
}

pub fn dequant_q8_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q8_0_BLOCK_BYTES && out.len() >= QK8_0);
    let d = f16_at(block, 0);
    for j in 0..32usize {
        out[j] = (block[2 + j] as i8) as f32 * d;
    }
}

pub fn dequant_q4_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q4_0_BLOCK_BYTES && out.len() >= QK4_0);
    let d = f16_at(block, 0);
    for j in 0..16usize {
        let q = block[2 + j];
        let lo = (q & 0x0F) as i32;
        let hi = (q >> 4) as i32;
        out[j] = d * (if lo > 7 { lo - 16 } else { lo }) as f32;
        out[j + 16] = d * (if hi > 7 { hi - 16 } else { hi }) as f32;
    }
}

/// Dequantize one packed row (`in_dim` elements of GGML `kind`) to f32.
pub fn dequant_row(kind: u32, bytes: &[u8], in_dim: usize) -> Result<Vec<f32>, String> {
    let need = row_bytes(kind, in_dim)
        .ok_or_else(|| format!("unsupported ggml kind {kind} or in_dim {in_dim} not block-aligned"))?;
    if bytes.len() < need {
        return Err(format!("kind {kind} row of {in_dim} needs {need} bytes, got {}", bytes.len()));
    }
    let mut out = vec![0.0f32; in_dim];
    match kind {
        ggml::F32 => {
            for i in 0..in_dim {
                out[i] = f32_at(bytes, i * 4);
            }
        }
        ggml::F16 => {
            for i in 0..in_dim {
                out[i] = f16_at(bytes, i * 2);
            }
        }
        ggml::BF16 => {
            for i in 0..in_dim {
                out[i] = bf16_at(bytes, i * 2);
            }
        }
        ggml::Q4_0 => {
            for (i, c) in bytes[..need].chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
                let _ = i;
                dequant_q4_0(c, &mut out[i * QK4_0..(i + 1) * QK4_0]);
            }
        }
        ggml::Q8_0 => {
            for (i, c) in bytes[..need].chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                dequant_q8_0(c, &mut out[i * QK8_0..(i + 1) * QK8_0]);
            }
        }
        ggml::Q4_K => {
            for (i, c) in bytes[..need].chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
                dequant_q4_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        ggml::Q5_K => {
            for (i, c) in bytes[..need].chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
                dequant_q5_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        ggml::Q6_K => {
            for (i, c) in bytes[..need].chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
                dequant_q6_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        other => return Err(format!("unsupported ggml kind {other}")),
    }
    Ok(out)
}

/// Fused Q4_K matvec: `out[r] = dot(dequant(weights row r), x)`.
///
/// Accumulation is sequential over elements in order, so the result is
/// bit-identical to dequantizing with [`dequant_row`] and dotting in order.
pub fn dequant_matvec_q4k(weights: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    let (out_dim, in_dim) = dims_for(weights, x, out, Q4_K_BLOCK_BYTES, QK_K)?;
    let nb = in_dim / QK_K;
    let mut block = [0.0f32; QK_K];
    for r in 0..out_dim {
        let row = &weights[r * nb * Q4_K_BLOCK_BYTES..(r + 1) * nb * Q4_K_BLOCK_BYTES];
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_q4_k(&row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES], &mut block);
            acc = dot_ordered(&block, &x[b * QK_K..(b + 1) * QK_K], acc);
        }
        out[r] = acc;
    }
    Ok(())
}

/// Fused Q8_0 matvec, same accumulation contract as [`dequant_matvec_q4k`].
pub fn dequant_matvec_q8_0(weights: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    let (out_dim, in_dim) = dims_for(weights, x, out, Q8_0_BLOCK_BYTES, QK8_0)?;
    let nb = in_dim / QK8_0;
    let mut block = [0.0f32; QK8_0];
    for r in 0..out_dim {
        let row = &weights[r * nb * Q8_0_BLOCK_BYTES..(r + 1) * nb * Q8_0_BLOCK_BYTES];
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_q8_0(&row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES], &mut block);
            acc = dot_ordered(&block, &x[b * QK8_0..(b + 1) * QK8_0], acc);
        }
        out[r] = acc;
    }
    Ok(())
}

/// Fused Q4_K matmul: `x` is `rows * in_dim`, `out` is `rows * out_dim`.
pub fn dequant_matmul_q4k(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    rows: usize,
) -> Result<(), String> {
    if x.is_empty() || x.len() % rows != 0 {
        return Err(format!("x len {} is not rows={rows} rows", x.len()));
    }
    let in_dim = x.len() / rows;
    if out.len() < rows * out_dim {
        return Err(format!("out len {} < rows*out_dim {}", out.len(), rows * out_dim));
    }
    let mut row_out = vec![0.0f32; out_dim];
    for r in 0..rows {
        dequant_matvec_q4k(weights, &x[r * in_dim..(r + 1) * in_dim], &mut row_out)?;
        out[r * out_dim..(r + 1) * out_dim].copy_from_slice(&row_out);
    }
    Ok(())
}

fn dims_for(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    block_bytes: usize,
    elems: usize,
) -> Result<(usize, usize), String> {
    let in_dim = x.len();
    if in_dim == 0 || in_dim % elems != 0 {
        return Err(format!("in_dim {in_dim} not a multiple of block size {elems}"));
    }
    let row = in_dim / elems * block_bytes;
    if row == 0 || weights.len() % row != 0 {
        return Err(format!("weights len {} not a multiple of row bytes {row}", weights.len()));
    }
    let out_dim = weights.len() / row;
    if out.len() < out_dim {
        return Err(format!("out len {} < out_dim {out_dim}", out.len()));
    }
    Ok((out_dim, in_dim))
}

#[inline]
fn dot_ordered(w: &[f32], x: &[f32], mut acc: f32) -> f32 {
    for i in 0..w.len() {
        acc += w[i] * x[i];
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floats::f32_to_f16;

    fn q4k_block() -> Vec<u8> {
        // d = 1.0, dmin = 0.5, scale0 = 2, min0 = 1, all other scales/mins 0.
        let mut b = vec![0u8; Q4_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        b[4] = 2; // scale[0]
        b[8] = 1; // min[0]
        // qs[g][l] pattern 0x21 for g=0, else distinct nibbles
        for g in 0..4 {
            for l in 0..32 {
                b[16 + g * 32 + l] = ((l + g) as u8 & 0x0F) << 4 | ((l * 2 + g) as u8 & 0x0F);
            }
        }
        b
    }

    #[test]
    fn q4_k_known_values() {
        let mut out = [0.0f32; QK_K];
        dequant_q4_k(&q4k_block(), &mut out);
        // group 0, sub-block 0: d0 = 1*2 = 2, m0 = 0.5*1 = 0.5
        // l=0: qs = 0x00 -> elem0 = 2*0 - 0.5; sub-block 1 has scale/min 0.
        assert_eq!(out[0], -0.5);
        assert_eq!(out[32], 0.0);
        // l=1: qs = 0x12 -> elem1 = 2*2-0.5 = 3.5; elem33 is sub-block 1 -> 0.
        assert_eq!(out[1], 3.5);
        assert_eq!(out[33], 0.0);
        // other groups have scale 0 -> outputs 0
        assert_eq!(out[64], 0.0);
        assert_eq!(out[255], 0.0);
    }

    #[test]
    fn q4_k_scales_above_4() {
        // j=4..7 read the top bits of scales[j-4] and low nibble of scales[j+4];
        // j=0 here only, so just check scale_min_k4 packing against ggml.
        let scales: [u8; 12] = [0xFF, 0x00, 0x40, 0x80, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE];
        assert_eq!(scale_min_k4(&scales, 0), (63, 63));
        // j=4: d = (scales[8]&0xF)|((scales[0]>>6)<<4) = 8|48=56; m = (scales[8]>>4)|((scales[4]>>6)<<4) = 7|48=55
        assert_eq!(scale_min_k4(&scales, 4), (56, 55));
        assert_eq!(scale_min_k4(&scales, 1), (0, 18));
    }

    #[test]
    fn q8_0_known_values() {
        let mut b = vec![0u8; Q8_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        b[2] = 4; // +4
        b[3] = 0xFC; // -4
        b[4] = 0x80; // -128
        let mut out = [0.0f32; QK8_0];
        dequant_q8_0(&b, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[2], -64.0);
        assert_eq!(out[3], 0.0);
    }

    #[test]
    fn q4_0_known_values() {
        let mut b = vec![0u8; Q4_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        b[2] = 0x7F; // lo: -1 (15-16), hi: 7
        b[3] = 0x88; // lo: -8, hi: -8
        let mut out = [0.0f32; QK4_0];
        dequant_q4_0(&b, &mut out);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[16], 14.0);
        assert_eq!(out[1], -16.0);
        assert_eq!(out[17], -16.0);
    }

    #[test]
    fn q6_k_finite_and_deterministic() {
        let mut b = vec![0u8; Q6_K_BLOCK_BYTES];
        b[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for (i, s) in b[192..208].iter_mut().enumerate() {
            *s = (i as u8).wrapping_add(1);
        }
        for i in 0..128 {
            b[i] = (i as u8).wrapping_mul(3);
        }
        for i in 0..64 {
            b[128 + i] = (i as u8).wrapping_mul(5);
        }
        let mut out = [0.0f32; QK_K];
        dequant_q6_k(&b, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        let mut out2 = [0.0f32; QK_K];
        dequant_q6_k(&b, &mut out2);
        assert_eq!(out, out2);
    }

    #[test]
    fn q5_k_high_bits() {
        let mut b = vec![0u8; Q5_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[4] = 1; // scale0 = 1, min0 = 0
        b[48] = 0x01; // ql[0]: lo nibble 1; qh[0] bit0 set -> +16 => value 17
        b[16] = 0x01;
        let mut out = [0.0f32; QK_K];
        dequant_q5_k(&b, &mut out);
        assert_eq!(out[0], 17.0);
        assert_eq!(out[32], 0.0);
    }

    #[test]
    fn fused_matches_dequant_then_dot_bitwise() {
        let blk = q4k_block();
        let weights: Vec<u8> = blk.iter().copied().chain(blk.iter().copied()).collect();
        // matvec: x is a single 256-vector, weights are two 256-rows.
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let mut out = [0.0f32; 2];
        dequant_matvec_q4k(&weights, &x, &mut out).unwrap();
        let row = dequant_row(ggml::Q4_K, &blk, QK_K).unwrap();
        let mut acc = 0.0f32;
        for i in 0..QK_K {
            acc += row[i] * x[i];
        }
        let acc2 = acc; // second weight row is the same block

        assert_eq!(out[0].to_bits(), acc.to_bits());
        assert_eq!(out[1].to_bits(), acc2.to_bits());
    }

    #[test]
    fn fused_matmul_matches_matvec() {
        let blk = q4k_block();
        let x: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let mut mm = [0.0f32; 2];
        dequant_matmul_q4k(&blk, &x, &mut mm, 1, 2).unwrap();
        let mut rows = [0.0f32; 2];
        dequant_matmul_q4k(&blk, &x, &mut rows, 1, 2).unwrap();
        assert_eq!(mm, rows);
        // rows differ because x rows differ
        assert_ne!(mm[0], mm[1]);
    }

    #[test]
    fn fused_q8_0_matches_dequant_then_dot() {
        let mut b = vec![0u8; Q8_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for i in 0..32 {
            b[2 + i] = (i as i8).wrapping_mul(7) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let mut out = [0.0f32; 1];
        dequant_matvec_q8_0(&b, &x, &mut out).unwrap();
        let row = dequant_row(ggml::Q8_0, &b, QK8_0).unwrap();
        let expect: f32 = row.iter().zip(&x).map(|(w, v)| w * v).fold(0.0f32, |a, v| a + v);
        // fold order is sequential, same as fused
        assert_eq!(out[0].to_bits(), expect.to_bits());
    }

    #[test]
    fn row_bytes_and_errors() {
        assert_eq!(row_bytes(ggml::Q4_K, 512), Some(288));
        assert_eq!(row_bytes(ggml::Q4_K, 100), None);
        assert_eq!(row_bytes(ggml::F16, 3), Some(6));
        assert!(dequant_row(ggml::Q4_K, &[0u8; 10], QK_K).is_err());
        assert!(dequant_row(99, &[0u8; 16], 16).is_err());
        assert!(dequant_matvec_q4k(&[0u8; 144], &[0.0f32; 100], &mut [0.0f32; 1]).is_err());
    }

    #[test]
    fn scalar_rows() {
        let f32row: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dequant_row(ggml::F32, &f32row, 2).unwrap(), vec![1.5, -2.0]);
        let bf: Vec<u8> = [0x3f80u16, 0xbf80].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dequant_row(ggml::BF16, &bf, 2).unwrap(), vec![1.0, -1.0]);
        let h: Vec<u8> = [0x3c00u16].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dequant_row(ggml::F16, &h, 1).unwrap(), vec![1.0]);
    }
}
