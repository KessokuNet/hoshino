//! Q6_K: 256 elements in 210 bytes.
//!
//! `ql` (128 bytes) | `qh` (64 bytes) | 16 signed 8-bit scales | `d` (f16 at
//! the end). The 6-bit codes are centered on 32; each 16-element group has its
//! own signed scale and all are multiplied by the final `d`.
//!
//! Blocks are 210 bytes, so a block start is not word aligned. The device
//! helpers use [`word_at`] to read words across that boundary.

use cubecl::prelude::*;

use crate::blocks::QK_K;
use crate::cube::{f16_word_at, i8_from_bits, word_at};
use crate::floats::f16_at;

pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q6K_QL_OFF: usize = 0;
pub const Q6K_QH_OFF: usize = 128;
pub const Q6K_SCALE_OFF: usize = 192;
pub const Q6K_D_OFF: usize = 208;

/// Typed view over one packed Q6_K block (host side).
#[derive(Clone, Copy)]
pub struct Q6KBlock<'a>(pub &'a [u8; Q6_K_BLOCK_BYTES]);

impl Q6KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) {
        dequant_q6_k(self.0, out);
    }
}

pub fn dequant_q6_k(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q6_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(block, Q6K_D_OFF);
    let ql = &block[Q6K_QL_OFF..Q6K_QL_OFF + 128];
    let qh = &block[Q6K_QH_OFF..Q6K_QH_OFF + 64];
    let sc = &block[Q6K_SCALE_OFF..Q6K_SCALE_OFF + 16];
    for half in 0..2usize {
        let qlb = half * 64;
        let qhb = half * 32;
        let scb = half * 8;
        for l in 0..32usize {
            let s0 = sc[scb + l / 16] as i8 as f32;
            let s1 = sc[scb + 2 + l / 16] as i8 as f32;
            let s2 = sc[scb + 4 + l / 16] as i8 as f32;
            let s3 = sc[scb + 6 + l / 16] as i8 as f32;
            let q1 = ((ql[qlb + l] & 0x0F) | ((qh[qhb + l] & 0x03) << 4)) as i32 - 32;
            let q2 = ((ql[qlb + l + 32] & 0x0F) | (((qh[qhb + l] >> 2) & 0x03) << 4)) as i32 - 32;
            let q3 = ((ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 0x03) << 4)) as i32 - 32;
            let q4 = ((ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 0x03) << 4)) as i32 - 32;
            out[half * 128 + l] = d * s0 * q1 as f32;
            out[half * 128 + 32 + l] = d * s1 * q2 as f32;
            out[half * 128 + 64 + l] = d * s2 * q3 as f32;
            out[half * 128 + 96 + l] = d * s3 * q4 as f32;
        }
    }
}

#[cube]
fn signed_scale_byte(word: u32, idx: usize) -> f32 {
    i8_from_bits((word >> u32::cast_from(idx * 8usize)) & 0xFFu32)
}

/// Dot one 64-element chunk of a Q6_K block against two packed Q8_1 blocks.
///
/// `block_byte` is the byte offset of the block in the word-addressed weight
/// buffer. `g` (0..4) selects the 64-element chunk (half = g / 2, low/high
/// nibbles = g % 2); `yb` is the first of its two activation blocks.
#[cube]
pub fn dot_q6k_chunk(
    w: &[u32],
    block_byte: usize,
    g: usize,
    y: &[u32],
    ys: &[f32],
    yb: usize,
) -> f32 {
    let half = g / 2usize;
    let part = g % 2usize;
    let ql_base = block_byte + half * 64usize;
    let qh_base = block_byte + Q6K_QH_OFF + half * 32usize;
    let sc_base = block_byte + Q6K_SCALE_OFF + half * 8usize + part * 4usize;
    let sc_word = word_at(w, sc_base);
    let d = f16_word_at(w, block_byte + Q6K_D_OFF);
    let ql_shift = u32::cast_from(part * 4usize);

    let mut acc = 0.0f32;
    #[unroll]
    for sub in 0..2usize {
        let yblk = yb + sub;
        let ybase = yblk * 8usize;
        let qh_shift = u32::cast_from(part * 4usize + sub * 2usize);
        #[unroll]
        for h in 0..2usize {
            let mut qsum = 0i32;
            #[unroll]
            for kk in 0..4usize {
                let qlw = word_at(w, ql_base + (sub * 8usize + h * 4usize + kk) * 4usize);
                let qhw = word_at(w, qh_base + (h * 4usize + kk) * 4usize);
                let qraw = ((qlw >> ql_shift) & 0x0F0F0F0Fu32)
                    | (((qhw >> qh_shift) & 0x03030303u32) << 4u32);
                let qc = ((qraw ^ 0x80808080u32) - 0x20202020u32) ^ 0x80808080u32;
                let yw = i32::cast_from(y[ybase + h * 4usize + kk]);
                qsum = dp4a(i32::cast_from(qc), yw, qsum);
            }
            let sc = signed_scale_byte(sc_word, sub * 2usize + h);
            acc += ys[yblk] * d * sc * f32::cast_from(qsum);
        }
    }
    acc
}

/// [`dot_q6k_chunk`] against f32 activations (format from `kq_fma` in infr).
#[cube]
pub fn dot_q6k_chunk_f32(w: &[u32], block_byte: usize, g: usize, x: &[f32], xb: usize) -> f32 {
    let half = g / 2usize;
    let part = g % 2usize;
    let ql_base = block_byte + half * 64usize;
    let qh_base = block_byte + Q6K_QH_OFF + half * 32usize;
    let sc_base = block_byte + Q6K_SCALE_OFF + half * 8usize + part * 4usize;
    let sc_word = word_at(w, sc_base);
    let d = f16_word_at(w, block_byte + Q6K_D_OFF);
    let ql_shift = u32::cast_from(part * 4usize);

    let mut acc = 0.0f32;
    #[unroll]
    for sub in 0..2usize {
        let qh_shift = u32::cast_from(part * 4usize + sub * 2usize);
        #[unroll]
        for h in 0..2usize {
            let mut qsum = 0.0f32;
            #[unroll]
            for kk in 0..4usize {
                let qlw = word_at(w, ql_base + (sub * 8usize + h * 4usize + kk) * 4usize);
                let qhw = word_at(w, qh_base + (h * 4usize + kk) * 4usize);
                let qraw = ((qlw >> ql_shift) & 0x0F0F0F0Fu32)
                    | (((qhw >> qh_shift) & 0x03030303u32) << 4u32);
                let xe = xb + sub * 32usize + h * 16usize + kk * 4usize;
                #[unroll]
                for j in 0..4usize {
                    let q =
                        f32::cast_from((qraw >> u32::cast_from(j * 8usize)) & 0xFFu32) - 32.0f32;
                    qsum += q * x[xe + j];
                }
            }
            let sc = signed_scale_byte(sc_word, sub * 2usize + h);
            acc += d * sc * qsum;
        }
    }
    acc
}
