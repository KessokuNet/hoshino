//! Q5_K: 256 elements in 176 bytes.
//!
//! `d` (f16) | `dmin` (f16) | 12 bytes of packed 6-bit scales/mins | 32 bytes
//! `qh` | 128 bytes `qs`. Each 32-element group of `qs` holds two nibbles,
//! with the fifth bit coming from `qh`: bit `2g` for the low nibble and bit
//! `2g + 1` for the high nibble of group `g`.
//!
//! The host [`dequant_q5_k`] is the test oracle. The device path reads one
//! 64-element chunk (8 `qs` words plus 8 `qh` words) and dots it against two
//! packed Q8_1 activation blocks.

use cubecl::prelude::*;

use crate::blocks::{QK_K, scale_min_k4};
use crate::cube::{f16_word_at, k4_scale_min};
use crate::floats::f16_at;

pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q5K_D_OFF: usize = 0;
pub const Q5K_DMIN_OFF: usize = 2;
pub const Q5K_SCALES_OFF: usize = 4;
pub const Q5K_QH_OFF: usize = 16;
pub const Q5K_QS_OFF: usize = 48;
pub const Q5_K_BLOCK_WORDS: usize = Q5_K_BLOCK_BYTES / 4;

/// Typed view over one packed Q5_K block (host side).
#[derive(Clone, Copy)]
pub struct Q5KBlock<'a>(pub &'a [u8; Q5_K_BLOCK_BYTES]);

impl Q5KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) {
        dequant_q5_k(self.0, out);
    }
}

pub fn dequant_q5_k(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q5_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(block, Q5K_D_OFF);
    let dmin = f16_at(block, Q5K_DMIN_OFF);
    let scales = &block[Q5K_SCALES_OFF..Q5K_SCALES_OFF + 12];
    let qh = &block[Q5K_QH_OFF..Q5K_QH_OFF + 32];
    let qs = &block[Q5K_QS_OFF..Q5K_QS_OFF + 128];
    let mut q = 0usize;
    let mut is = 0usize;
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for j in (0..QK_K).step_by(64) {
        let (sc0, m0) = scale_min_k4(scales, is);
        let (sc1, m1) = scale_min_k4(scales, is + 1);
        let d1 = d * sc0 as f32;
        let mm1 = dmin * m0 as f32;
        let d2 = d * sc1 as f32;
        let mm2 = dmin * m1 as f32;
        for l in 0..32usize {
            let byte = qs[q + l];
            let lo = (byte & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi = (byte >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            out[j + l] = d1 * lo as f32 - mm1;
            out[j + l + 32] = d2 * hi as f32 - mm2;
        }
        q += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// Dot one 64-element chunk of a Q5_K block against two packed Q8_1 blocks.
#[cube]
pub fn dot_q5k_chunk(
    w: &[u32],
    block_word: usize,
    g: usize,
    y: &[u32],
    ys: &[f32],
    yb: usize,
) -> f32 {
    let s0 = w[block_word + 1usize];
    let s1 = w[block_word + 2usize];
    let s2 = w[block_word + 3usize];
    let d = f16_word_at(w, block_word * 4usize);
    let dmin = f16_word_at(w, block_word * 4usize + Q5K_DMIN_OFF);

    let (sc0, m0) = k4_scale_min(s0, s1, s2, 2usize * g);
    let (sc1, m1) = k4_scale_min(s0, s1, s2, 2usize * g + 1usize);

    let qbase = block_word + Q5K_QS_OFF / 4usize + g * 8usize;
    let qhbase = block_word + Q5K_QH_OFF / 4usize;
    let ybase = yb * 8usize;
    let sh_lo = u32::cast_from(2usize * g);
    let sh_hi = u32::cast_from(2usize * g + 1usize);

    let mut qsum0 = 0i32;
    let mut ysum0 = 0i32;
    let mut qsum1 = 0i32;
    let mut ysum1 = 0i32;
    #[unroll]
    for k in 0..8usize {
        let qw = w[qbase + k];
        let qh = w[qhbase + k];
        let lo = (qw & 0x0F0F0F0Fu32) | (((qh >> sh_lo) & 0x01010101u32) << 4u32);
        let hi = ((qw >> 4u32) & 0x0F0F0F0Fu32) | (((qh >> sh_hi) & 0x01010101u32) << 4u32);
        let yw0 = i32::cast_from(y[ybase + k]);
        let yw1 = i32::cast_from(y[ybase + 8usize + k]);
        qsum0 = dp4a(i32::cast_from(lo), yw0, qsum0);
        qsum1 = dp4a(i32::cast_from(hi), yw1, qsum1);
        ysum0 = dp4a(yw0, 0x01010101i32, ysum0);
        ysum1 = dp4a(yw1, 0x01010101i32, ysum1);
    }

    let a0 = ys[yb]
        * (d * f32::cast_from(sc0) * f32::cast_from(qsum0)
            - dmin * f32::cast_from(m0) * f32::cast_from(ysum0));
    let a1 = ys[yb + 1usize]
        * (d * f32::cast_from(sc1) * f32::cast_from(qsum1)
            - dmin * f32::cast_from(m1) * f32::cast_from(ysum1));
    a0 + a1
}

/// [`dot_q5k_chunk`] against f32 activations (format from `kq_fma` in infr).
#[cube]
pub fn dot_q5k_chunk_f32(w: &[u32], block_word: usize, g: usize, x: &[f32], xb: usize) -> f32 {
    let s0 = w[block_word + 1usize];
    let s1 = w[block_word + 2usize];
    let s2 = w[block_word + 3usize];
    let d = f16_word_at(w, block_word * 4usize);
    let dmin = f16_word_at(w, block_word * 4usize + Q5K_DMIN_OFF);

    let (sc0, m0) = k4_scale_min(s0, s1, s2, 2usize * g);
    let (sc1, m1) = k4_scale_min(s0, s1, s2, 2usize * g + 1usize);

    let qbase = block_word + Q5K_QS_OFF / 4usize + g * 8usize;
    let qhbase = block_word + Q5K_QH_OFF / 4usize;
    let sh_lo = u32::cast_from(2usize * g);
    let sh_hi = u32::cast_from(2usize * g + 1usize);

    let mut qsum0 = 0.0f32;
    let mut xsum0 = 0.0f32;
    let mut qsum1 = 0.0f32;
    let mut xsum1 = 0.0f32;
    #[unroll]
    for k in 0..8usize {
        let qw = w[qbase + k];
        let qh = w[qhbase + k];
        let lo = (qw & 0x0F0F0F0Fu32) | (((qh >> sh_lo) & 0x01010101u32) << 4u32);
        let hi = ((qw >> 4u32) & 0x0F0F0F0Fu32) | (((qh >> sh_hi) & 0x01010101u32) << 4u32);
        #[unroll]
        for j in 0..4usize {
            let sh = u32::cast_from(j * 8usize);
            let x0 = x[xb + k * 4usize + j];
            let x1 = x[xb + 32usize + k * 4usize + j];
            qsum0 += f32::cast_from((lo >> sh) & 0xFFu32) * x0;
            xsum0 += x0;
            qsum1 += f32::cast_from((hi >> sh) & 0xFFu32) * x1;
            xsum1 += x1;
        }
    }

    let d0 = d * f32::cast_from(sc0);
    let m0 = dmin * f32::cast_from(m0);
    let d1 = d * f32::cast_from(sc1);
    let m1 = dmin * f32::cast_from(m1);
    (d0 * qsum0 - m0 * xsum0) + (d1 * qsum1 - m1 * xsum1)
}
