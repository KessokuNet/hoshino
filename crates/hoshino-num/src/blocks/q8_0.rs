//! Q8_0: 32 elements in 34 bytes.
//!
//! Layout: `d` (f16) | 32 signed 8-bit values. Nothing is bit-packed, so a
//! lane reads one 4-byte word of `qs` and dots four elements.

use cubecl::prelude::*;

use crate::cube::{f16_word_at, word_at};
use crate::floats::f16_at;

pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const QK8_0: usize = 32;
pub const Q8_0_QS_OFF: usize = 2;

/// Typed view over one packed Q8_0 block (host side).
#[derive(Clone, Copy)]
pub struct Q8_0Block<'a>(pub &'a [u8; Q8_0_BLOCK_BYTES]);

impl Q8_0Block<'_> {
    pub fn dequant(&self, out: &mut [f32; QK8_0]) {
        dequant_q8_0(self.0, out);
    }
}

pub fn dequant_q8_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q8_0_BLOCK_BYTES && out.len() >= QK8_0);
    let d = f16_at(block, 0);
    for j in 0..32usize {
        out[j] = (block[Q8_0_QS_OFF + j] as i8) as f32 * d;
    }
}

// ---- device side ----

/// The 4 elements one lane owns when it reads a 4-byte word of a Q8_0 block.
#[derive(CubeType, Clone, Copy)]
pub struct Q8_0Word {
    pub d: f32,
    /// four signed 8-bit values
    pub q: u32,
    /// element offset of the word within the 32-element block
    pub off: u32,
}

/// Word `wi` (0..8) of the Q8_0 block at byte `base` of `w`.
#[cube]
pub fn load_q8_0_word(w: &[u32], base: usize, wi: usize) -> Q8_0Word {
    Q8_0Word {
        d: f16_word_at(w, base),
        q: word_at(w, base + Q8_0_QS_OFF + wi * 4usize),
        off: u32::cast_from(wi * 4usize),
    }
}

#[cube]
impl Q8_0Word {
    /// Dot of this word's 4 elements against a Q8-quantized activation row
    /// (`y` int8 values in `i32`, `ys` per-32-element block scales).
    pub fn dot_q8(
        &self,
        y: &[Vector<i32, Const<4>>],
        ys: &[f32],
        xbase: usize,
        sbase: usize,
    ) -> f32 {
        let off = (xbase + usize::cast_from(self.off)) / 4usize;
        let v = y[off];
        let mut s1 = 0i32;
        #[unroll]
        for k in 0..4usize {
            let q = i32::cast_from((self.q >> u32::cast_from(k * 8usize)) & 0xFFu32);
            let qs = if q >= 128i32 { q - 256i32 } else { q };
            s1 += qs * v.extract(k);
        }
        ys[sbase + usize::cast_from(self.off) / 32usize] * self.d * f32::cast_from(s1)
    }
}
