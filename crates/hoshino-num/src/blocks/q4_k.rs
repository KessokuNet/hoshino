//! Q4_K: 256 elements in 144 bytes.
//!
//! Layout: `d` (f16) | `dmin` (f16) | 12 packed 6-bit scale/min bytes |
//! 128 bytes of nibble pairs (`qs`), where byte `g*32 + l` holds element
//! `g*64 + l` in its low nibble and `g*64 + l + 32` in its high nibble.
//! The host [`dequant_q4_k`] is the test oracle; [`Q4KWord`] is the device
//! view a lane reads for its slice of a block.

use cubecl::prelude::*;

use crate::blocks::{scale_min_k4, QK_K};
use crate::cube::{f16_bits_to_f32, k4_scale_min};
use crate::floats::f16_at;

pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q4K_D_OFF: usize = 0;
pub const Q4K_DMIN_OFF: usize = 2;
pub const Q4K_SCALES_OFF: usize = 4;
pub const Q4K_QS_OFF: usize = 16;

/// Typed view over one packed Q4_K block (host side).
#[derive(Clone, Copy)]
pub struct Q4KBlock<'a>(pub &'a [u8; Q4_K_BLOCK_BYTES]);

impl Q4KBlock<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_K]) {
        dequant_q4_k(self.0, out);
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

// ---- device side ----

/// The 8 elements one lane owns when it reads a 4-byte q-word of a Q4_K
/// block: four low-nibble elements at `lo_off` and four high-nibble elements
/// at `lo_off + 32`, already scaled by their sub-block's `(d, dmin)`.
#[derive(CubeType, Clone, Copy)]
pub struct Q4KWord {
    pub d_lo: f32,
    pub m_lo: f32,
    pub d_hi: f32,
    pub m_hi: f32,
    /// four packed nibble bytes
    pub q: u32,
    /// element offset of the low-nibble group within the 256-element block
    pub lo_off: u32,
}

/// Q-word `wi` (0..32) of the Q4_K block at byte `base` of `w`.
#[cube]
pub fn load_q4k_word(w: &[u32], base: usize, wi: usize) -> Q4KWord {
    let bw = base / 4usize; // Q4_K blocks are 144 bytes: word aligned
    let d = f16_bits_to_f32(w[bw] & 0xFFFFu32);
    let dmin = f16_bits_to_f32(w[bw] >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = wi / 8usize;
    let (sc_lo, mn_lo) = k4_scale_min(s0, s1, s2, 2usize * g);
    let (sc_hi, mn_hi) = k4_scale_min(s0, s1, s2, 2usize * g + 1usize);
    Q4KWord {
        d_lo: d * f32::cast_from(sc_lo),
        m_lo: dmin * f32::cast_from(mn_lo),
        d_hi: d * f32::cast_from(sc_hi),
        m_hi: dmin * f32::cast_from(mn_hi),
        q: w[bw + 4usize + wi],
        lo_off: u32::cast_from(g * 64usize + (wi % 8usize) * 4usize),
    }
}

#[cube]
impl Q4KWord {
    /// Dot of this word's 8 elements against `x`, which starts at the
    /// block's element 0.
    pub fn dot(&self, x: &[f32], xbase: usize) -> f32 {
        let off = xbase + usize::cast_from(self.lo_off);
        let mut acc = 0.0f32;
        for k in 0..4usize {
            let sh = u32::cast_from(k * 8usize);
            let qlo = (self.q >> sh) & 0x0Fu32;
            let qhi = (self.q >> (sh + 4u32)) & 0x0Fu32;
            acc += (self.d_lo * f32::cast_from(qlo) - self.m_lo) * x[off + k];
            acc += (self.d_hi * f32::cast_from(qhi) - self.m_hi) * x[off + 32usize + k];
        }
        acc
    }
}
