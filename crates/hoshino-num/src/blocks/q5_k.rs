//! Q5_K: 256 elements in 176 bytes.
//!
//! Layout: `d` (f16) | `dmin` (f16) | 12 packed scale/min bytes | 32 bytes
//! of high bits (`qh`) | 128 bytes of nibble pairs (`ql`). Element
//! `g*64 + l` is the low nibble of `ql[g*32 + l]` plus bit `2*g` of `qh[l]`;
//! element `g*64 + l + 32` is the high nibble plus bit `2*g + 1`.

use cubecl::prelude::*;

use crate::blocks::{QK_K, scale_min_k4};
use crate::cube::{f16_bits_to_f32, k4_scale_min};
use crate::floats::f16_at;

pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q5K_D_OFF: usize = 0;
pub const Q5K_DMIN_OFF: usize = 2;
pub const Q5K_SCALES_OFF: usize = 4;
pub const Q5K_QH_OFF: usize = 16;
pub const Q5K_QS_OFF: usize = 48;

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
    let ql = &block[Q5K_QS_OFF..Q5K_QS_OFF + 128];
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

// ---- device side ----

/// The 8 elements one lane owns when it reads a 4-byte q-word of a Q5_K
/// block; the fifth bit of each element comes from `qh`.
#[derive(CubeType, Clone, Copy)]
pub struct Q5KWord {
    pub d_lo: f32,
    pub m_lo: f32,
    pub d_hi: f32,
    pub m_hi: f32,
    /// four packed nibble bytes
    pub q: u32,
    /// the four `qh` bytes carrying the fifth bits of those nibbles
    pub qh: u32,
    /// bit index in each `qh` byte of the low-nibble fifth bit (2 * group)
    pub slot: u32,
    /// element offset of the low-nibble group within the 256-element block
    pub lo_off: u32,
}

/// Q-word `wi` (0..32) of the Q5_K block at byte `base` of `w`.
#[cube]
pub fn load_q5k_word(w: &[u32], base: usize, wi: usize) -> Q5KWord {
    let bw = base / 4usize; // Q5_K blocks are 176 bytes: word aligned
    let d = f16_bits_to_f32(w[bw] & 0xFFFFu32);
    let dmin = f16_bits_to_f32(w[bw] >> 16u32);
    let s0 = w[bw + 1usize];
    let s1 = w[bw + 2usize];
    let s2 = w[bw + 3usize];
    let g = wi / 8usize;
    let (sc_lo, mn_lo) = k4_scale_min(s0, s1, s2, 2usize * g);
    let (sc_hi, mn_hi) = k4_scale_min(s0, s1, s2, 2usize * g + 1usize);
    Q5KWord {
        d_lo: d * f32::cast_from(sc_lo),
        m_lo: dmin * f32::cast_from(mn_lo),
        d_hi: d * f32::cast_from(sc_hi),
        m_hi: dmin * f32::cast_from(mn_hi),
        q: w[bw + 12usize + wi],
        qh: w[bw + 4usize + (wi % 8usize)],
        slot: u32::cast_from(2usize * g),
        lo_off: u32::cast_from(g * 64usize + (wi % 8usize) * 4usize),
    }
}

/// One lane's four q-words of a Q5_K block plus the group's scale/min pair
/// and the four `qh` bytes that carry their fifth bits. Blocks are 176 bytes
/// = 11 vectors (1 header, 2 `qh`, 8 q chunks).
#[derive(CubeType, Clone, Copy)]
pub struct Q5KChunk {
    pub d_lo: f32,
    pub m_lo: f32,
    pub d_hi: f32,
    pub m_hi: f32,
    /// bit index in each `qh` byte of the low-nibble fifth bit (2 * group)
    pub slot: u32,
    pub q: Vector<u32, Const<4>>,
    pub qh: Vector<u32, Const<4>>,
    pub lo_off: u32,
}

/// Chunk `c` (0..8) of the Q5_K block starting at vector `base`.
#[cube]
pub fn load_q5k_chunk(w: &[Vector<u32, Const<4>>], base: usize, c: usize) -> Q5KChunk {
    let hdr = w[base];
    let d = f16_bits_to_f32(hdr.extract(0usize) & 0xFFFFu32);
    let dmin = f16_bits_to_f32(hdr.extract(0usize) >> 16u32);
    let s0 = hdr.extract(1usize);
    let s1 = hdr.extract(2usize);
    let s2 = hdr.extract(3usize);
    let g = c / 2usize;
    let (sc_lo, mn_lo) = k4_scale_min(s0, s1, s2, 2usize * g);
    let (sc_hi, mn_hi) = k4_scale_min(s0, s1, s2, 2usize * g + 1usize);
    Q5KChunk {
        d_lo: d * f32::cast_from(sc_lo),
        m_lo: dmin * f32::cast_from(mn_lo),
        d_hi: d * f32::cast_from(sc_hi),
        m_hi: dmin * f32::cast_from(mn_hi),
        slot: u32::cast_from(2usize * g),
        q: w[base + 3usize + c],
        qh: w[base + 1usize + (c % 2usize)],
        lo_off: u32::cast_from(g * 64usize + (c % 2usize) * 16usize),
    }
}

#[cube]
impl Q5KChunk {
    /// Dot of the chunk's 32 elements against a Q8-quantized activation row.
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
        let mut s1_lo = 0i32;
        let mut s1_hi = 0i32;
        let mut s2_lo = 0i32;
        let mut s2_hi = 0i32;
        #[unroll]
        for k in 0..4usize {
            let qw = self.q.extract(k);
            let bh = self.qh.extract(k);
            let vlo = y[off + k];
            let vhi = y[off + 8usize + k];
            #[unroll]
            for e in 0..4usize {
                let sh = u32::cast_from(e * 8usize);
                let b = (bh >> sh) & 0xFFu32;
                let qlo =
                    i32::cast_from(((qw >> sh) & 0x0Fu32) + 16u32 * ((b >> self.slot) & 1u32));
                let qhi = i32::cast_from(
                    ((qw >> (sh + 4u32)) & 0x0Fu32) + 16u32 * ((b >> (self.slot + 1u32)) & 1u32),
                );
                let yl = vlo.extract(e);
                let yh = vhi.extract(e);
                s1_lo += qlo * yl;
                s1_hi += qhi * yh;
                s2_lo += yl;
                s2_hi += yh;
            }
        }
        ys[blk] * (self.d_lo * f32::cast_from(s1_lo) - self.m_lo * f32::cast_from(s2_lo))
            + ys[blk + 1usize]
                * (self.d_hi * f32::cast_from(s1_hi) - self.m_hi * f32::cast_from(s2_hi))
    }
}

#[cube]
impl Q5KWord {
    /// Dot of this word's 8 elements against a Q8-quantized activation row
    /// (`y` int8 values in `i32`, `ys` per-32-element block scales); `xbase`
    /// and `sbase` locate the block's element 0 in `y` and its first block
    /// scale in `ys`. Both sub-blocks accumulate as integers.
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
        let vhi = y[off + 8usize];
        let mut s1_lo = 0i32;
        let mut s1_hi = 0i32;
        let mut s2_lo = 0i32;
        let mut s2_hi = 0i32;
        #[unroll]
        for k in 0..4usize {
            let sh = u32::cast_from(k * 8usize);
            let bh = (self.qh >> sh) & 0xFFu32;
            let qlo =
                i32::cast_from(((self.q >> sh) & 0x0Fu32) + 16u32 * ((bh >> self.slot) & 1u32));
            let qhi = i32::cast_from(
                ((self.q >> (sh + 4u32)) & 0x0Fu32) + 16u32 * ((bh >> (self.slot + 1u32)) & 1u32),
            );
            let ylo = vlo.extract(k);
            let yhi = vhi.extract(k);
            s1_lo += qlo * ylo;
            s1_hi += qhi * yhi;
            s2_lo += ylo;
            s2_hi += yhi;
        }
        ys[blk] * (self.d_lo * f32::cast_from(s1_lo) - self.m_lo * f32::cast_from(s2_lo))
            + ys[blk + 1usize]
                * (self.d_hi * f32::cast_from(s1_hi) - self.m_hi * f32::cast_from(s2_hi))
    }
}
