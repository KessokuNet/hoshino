//! Q6_K: 256 elements in 210 bytes.
//!
//! Layout: 128 bytes of nibble pairs (`ql`) | 64 bytes of 2-bit high parts
//! (`qh`) | 16 signed 8-bit sub-block scales | `d` (f16) at the end. Element
//! `h*128 + g*32 + l` is nibble `g` of `ql` plus bits `2*g..2*g+2` of
//! `qh[l]`, minus 32, scaled by `d * sc[h*8 + l/16 + 2*g]`.
//!
//! The block is 210 bytes, so a block base is word aligned only for even
//! block indices: the device loader reads through `word_at`.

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
    let ql_all = &block[Q6K_QL_OFF..Q6K_QL_OFF + 128];
    let qh_all = &block[Q6K_QH_OFF..Q6K_QH_OFF + 64];
    let sc_all = &block[Q6K_SCALE_OFF..Q6K_SCALE_OFF + 16];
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

// ---- device side ----

/// The 8 elements one lane owns when it reads a 4-byte q-word of a Q6_K
/// block: four low-nibble elements at `lo_off` and four high-nibble elements
/// at `lo_off + 64`, each group with its own `d * scale`.
#[derive(CubeType, Clone, Copy)]
pub struct Q6KWord {
    /// `d` times the signed sub-block scale of the low-nibble group
    pub s_lo: f32,
    /// `d` times the signed sub-block scale of the high-nibble group
    pub s_hi: f32,
    /// four packed nibble bytes
    pub ql: u32,
    /// the four `qh` bytes carrying the 2-bit high parts of those nibbles
    pub qh: u32,
    /// bit index in each `qh` byte of the low-nibble high part (0 or 2)
    pub slot: u32,
    /// element offset of the low-nibble group within the 256-element block
    pub lo_off: u32,
}

/// Q-word `wi` (0..32) of the Q6_K block at byte `base` of `w`.
#[cube]
pub fn load_q6k_word(w: &[u32], base: usize, wi: usize) -> Q6KWord {
    let h = wi / 16usize; // which 128-element half
    let b = wi % 16usize; // ql word within the half
    let g_lo = b / 8usize; // nibble group of the low-nibble elements (0 or 1)
    let l0 = (b % 8usize) * 4usize;
    let is = l0 / 16usize;
    let d = f16_word_at(w, base + Q6K_D_OFF);
    let sw = Q6K_SCALE_OFF + h * 8usize;
    let sh = u32::cast_from((is + 2usize * g_lo) * 8usize);
    let s_lo = d * i8_from_bits((word_at(w, base + sw) >> sh) & 0xFFu32);
    let s_hi = d * i8_from_bits((word_at(w, base + sw + 4usize) >> sh) & 0xFFu32);
    Q6KWord {
        s_lo,
        s_hi,
        ql: word_at(w, base + Q6K_QL_OFF + wi * 4usize),
        qh: word_at(w, base + Q6K_QH_OFF + (h * 8usize + (b % 8usize)) * 4usize),
        slot: u32::cast_from(2usize * g_lo),
        lo_off: u32::cast_from(h * 128usize + g_lo * 32usize + l0),
    }
}

#[cube]
impl Q6KWord {
    /// Dot of this word's 8 elements against a Q8-quantized activation row
    /// (`y` int8 values in `i32`, `ys` per-32-element block scales); `xbase`
    /// and `sbase` locate the block's element 0 in `y` and its first block
    /// scale in `ys`. The two sub-blocks are 64 elements apart and accumulate
    /// as integers.
    pub fn dot_q8(
        &self,
        y: &[Vector<i32, Const<4>>],
        ys: &[f32],
        xbase: usize,
        sbase: usize,
    ) -> f32 {
        let lo_off = usize::cast_from(self.lo_off);
        let off = (xbase + lo_off) / 4usize;
        let blk = sbase + lo_off / 32usize;
        let vlo = y[off];
        let vhi = y[off + 16usize];
        let mut s1_lo = 0i32;
        let mut s1_hi = 0i32;
        let mut s2_lo = 0i32;
        let mut s2_hi = 0i32;
        #[unroll]
        for k in 0..4usize {
            let sh = u32::cast_from(k * 8usize);
            let bh = (self.qh >> sh) & 0xFFu32;
            let lo =
                i32::cast_from(((self.ql >> sh) & 0x0Fu32) | (((bh >> self.slot) & 3u32) << 4u32));
            let hi = i32::cast_from(
                ((self.ql >> (sh + 4u32)) & 0x0Fu32)
                    | (((bh >> (self.slot + 4u32)) & 3u32) << 4u32),
            );
            let ylo = vlo.extract(k);
            let yhi = vhi.extract(k);
            s1_lo += lo * ylo;
            s1_hi += hi * yhi;
            s2_lo += ylo;
            s2_hi += yhi;
        }
        ys[blk] * self.s_lo * (f32::cast_from(s1_lo) - 32.0f32 * f32::cast_from(s2_lo))
            + ys[blk + 2usize]
                * self.s_hi
                * (f32::cast_from(s1_hi) - 32.0f32 * f32::cast_from(s2_hi))
    }

    /// Write this word's 8 dequantized elements into `out` at the block's
    /// element 0 (embedding lookup).
    pub fn store(&self, out: &mut [f32], xbase: usize) {
        let off = xbase + usize::cast_from(self.lo_off);
        for k in 0..4usize {
            let sh = u32::cast_from(k * 8usize);
            let bh = (self.qh >> sh) & 0xFFu32;
            let lo = ((self.ql >> sh) & 0x0Fu32) | (((bh >> self.slot) & 3u32) << 4u32);
            let hi = ((self.ql >> (sh + 4u32)) & 0x0Fu32)
                | (((bh >> (self.slot + 4u32)) & 3u32) << 4u32);
            out[off + k] = self.s_lo * (f32::cast_from(lo) - 32.0f32);
            out[off + 64usize + k] = self.s_hi * (f32::cast_from(hi) - 32.0f32);
        }
    }
}
