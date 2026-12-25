//! Q4_0: 32 elements in 18 bytes.
//!
//! Layout: `d` (f16) | 16 nibble pairs. Byte `l` holds element `l` in its
//! low nibble and `l + 16` in its high nibble, both signed 4-bit centered
//! on 8.

use cubecl::prelude::*;

use crate::cube::{f16_word_at, word_at};
use crate::floats::f16_at;

pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const QK4_0: usize = 32;
pub const Q4_0_QS_OFF: usize = 2;

/// Typed view over one packed Q4_0 block (host side).
#[derive(Clone, Copy)]
pub struct Q4_0Block<'a>(pub &'a [u8; Q4_0_BLOCK_BYTES]);

impl Q4_0Block<'_> {
    pub fn dequant(&self, out: &mut [f32; QK4_0]) {
        dequant_q4_0(self.0, out);
    }
}

pub fn dequant_q4_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= Q4_0_BLOCK_BYTES && out.len() >= QK4_0);
    let d = f16_at(block, 0);
    for j in 0..16usize {
        let q = block[Q4_0_QS_OFF + j];
        let lo = (q & 0x0F) as i32;
        let hi = (q >> 4) as i32;
        out[j] = d * (if lo > 7 { lo - 16 } else { lo }) as f32;
        out[j + 16] = d * (if hi > 7 { hi - 16 } else { hi }) as f32;
    }
}

// ---- device side ----

/// The 8 elements one lane owns when it reads a 4-byte word of a Q4_0
/// block: four low-nibble elements at `lo_off`, four high-nibble at 16 past.
#[derive(CubeType, Clone, Copy)]
pub struct Q4_0Word {
    pub d: f32,
    /// four packed nibble bytes
    pub q: u32,
    /// element offset of the low-nibble group within the 32-element block
    pub lo_off: u32,
}

/// Word `wi` (0..4) of the Q4_0 block at byte `base` of `w`.
#[cube]
pub fn load_q4_0_word(w: &[u32], base: usize, wi: usize) -> Q4_0Word {
    Q4_0Word {
        d: f16_word_at(w, base),
        q: word_at(w, base + Q4_0_QS_OFF + wi * 4usize),
        lo_off: u32::cast_from(wi * 4usize),
    }
}

#[cube]
impl Q4_0Word {
    /// Dot of this word's 8 elements against a Q8-quantized activation row
    /// (`y` int8 values in `i32`, `ys` per-32-element block scales).
    pub fn dot_q8(
        &self,
        y: &[Vector<i32, Const<4>>],
        ys: &[f32],
        xbase: usize,
        sbase: usize,
    ) -> f32 {
        let off = (xbase + usize::cast_from(self.lo_off)) / 4usize;
        let vlo = y[off];
        let vhi = y[off + 4usize];
        let mut s1 = 0i32;
        #[unroll]
        for k in 0..4usize {
            let sh = u32::cast_from(k * 8usize);
            s1 += s4((self.q >> sh) & 0x0Fu32) * vlo.extract(k);
            s1 += s4((self.q >> (sh + 4u32)) & 0x0Fu32) * vhi.extract(k);
        }
        ys[sbase] * self.d * f32::cast_from(s1)
    }
}

/// A signed 4-bit value centered on 8.
#[cube]
fn s4(bits: u32) -> i32 {
    let v = i32::cast_from(bits);
    if v > 7i32 { v - 16i32 } else { v }
}
