//! PQ2_0: 128 elements in 34 bytes (GGML type 142).
//!
//! Prism's group-128 form of Q2_0, not upstream Q2_0 (type 42, group 64).
//! Layout: `d` (f16) | 32 bytes of 2-bit codes, four per byte, least
//! significant slot first. Element `j` is `(code - 1) * d`, so the four codes
//! are -1, 0, +1 and +2. Ternary checkpoints only store the first three.
//!
//! The device dot never expands a code into a weight. One `u32` holds 16
//! codes. Their low bits and high bits are the two planes, interleaved on
//! even/odd bit positions rather than stored as two separate words. For each
//! activation the planes select a contribution:
//!
//! - high and not low: `+y` (code 10)
//! - neither: `-y` (code 00)
//! - both: `+2y` (code 11)
//! - low and not high: nothing (code 01)
//!
//! `pos - neg` alone is the ternary subset. It is short by `2y` when both
//! bits are set, so the both-bits term stays in the sum.

use cubecl::prelude::*;

use crate::cube::{f16_word_at, word_at};
use crate::floats::f16_at;

pub const PQ2_0_BLOCK_BYTES: usize = 34;
pub const QK_PQ2_0: usize = 128;
pub const PQ2_0_QS_OFF: usize = 2;

/// Typed view over one packed PQ2_0 block (host side).
#[derive(Clone, Copy)]
pub struct Pq2Block<'a>(pub &'a [u8; PQ2_0_BLOCK_BYTES]);

impl Pq2Block<'_> {
    pub fn dequant(&self, out: &mut [f32; QK_PQ2_0]) {
        dequant_pq2_0(self.0, out);
    }
}

pub fn dequant_pq2_0(block: &[u8], out: &mut [f32]) {
    debug_assert!(block.len() >= PQ2_0_BLOCK_BYTES && out.len() >= QK_PQ2_0);
    let d = f16_at(block, 0);
    for j in 0..QK_PQ2_0 {
        let code = i32::from((block[PQ2_0_QS_OFF + j / 4] >> ((j % 4) * 2)) & 3);
        out[j] = (code - 1) as f32 * d;
    }
}

// ---- device side ----

/// 32 weights (two `u32`s of interleaved 2-bit codes) and the block scale.
///
/// 32 matches one Q8 activation block, so the integer sum takes a single
/// activation scale. A 128-element block is four of these slices.
#[derive(CubeType, Clone, Copy)]
pub struct Pq2Slice {
    pub d: f32,
    /// codes 0..15, four per byte, low slot first
    pub lo: u32,
    /// codes 16..31
    pub hi: u32,
    /// element offset of this slice within the 128-element block
    pub off: u32,
}

/// Slice `si` (0..4) of the PQ2_0 block at byte `base` of `w`.
#[cube]
pub fn load_pq2_slice(w: &[u32], base: usize, si: usize) -> Pq2Slice {
    let qs = base + PQ2_0_QS_OFF + si * 8usize;
    Pq2Slice {
        d: f16_word_at(w, base),
        lo: word_at(w, qs),
        hi: word_at(w, qs + 4usize),
        off: u32::cast_from(si * 32usize),
    }
}

#[cube]
impl Pq2Slice {
    /// Dot of this slice's 32 codes against one Q8 activation block.
    ///
    /// `y` is int8 values in `i32` lanes, `ys` one scale per 32 elements.
    /// `sbase` is that scale's index. The only floating multiply is the
    /// product of the two scales with the integer sum.
    pub fn dot_q8(
        &self,
        y: &[Vector<i32, Const<4>>],
        ys: &[f32],
        xbase: usize,
        sbase: usize,
    ) -> f32 {
        let base = (xbase + usize::cast_from(self.off)) / 4usize;
        let acc = pq2_word_dot(self.lo, y, base) + pq2_word_dot(self.hi, y, base + 4usize);
        ys[sbase] * self.d * f32::cast_from(acc)
    }
}

/// Write this slice's 32 codes as f32 weights. Embedding lookup materializes
/// one row; the matmul path does not.
#[cube]
pub fn store_pq2_slice(slice: Pq2Slice, out: &mut [f32], elem: usize) {
    let base = elem + usize::cast_from(slice.off);
    store_pq2_word(slice.lo, out, base, slice.d);
    store_pq2_word(slice.hi, out, base + 16usize, slice.d);
}

#[cube]
fn store_pq2_word(word: u32, out: &mut [f32], base: usize, d: f32) {
    #[unroll]
    for b in 0..4usize {
        let byte = (word >> u32::cast_from(b * 8usize)) & 0xFFu32;
        #[unroll]
        for k in 0..4usize {
            let code = (byte >> u32::cast_from(k * 2usize)) & 3u32;
            out[base + b * 4usize + k] = (f32::cast_from(code) - 1.0f32) * d;
        }
    }
}

/// Integer dot of one word (16 codes) against 16 activation lanes.
#[cube]
fn pq2_word_dot(word: u32, y: &[Vector<i32, Const<4>>], base: usize) -> i32 {
    let mut acc = 0i32;
    #[unroll]
    for b in 0..4usize {
        let byte = (word >> u32::cast_from(b * 8usize)) & 0xFFu32;
        acc += pq2_byte_dot(byte, y[base + b]);
    }
    acc
}

/// `(code - 1)` as bit-plane selects over four activation lanes.
///
/// Low bits of the four slots sit on mask `0x55`. High bits are shifted onto
/// the same lanes. `pos` / `neg` / `both` are those lanes, not unpacked weights.
#[cube]
fn pq2_byte_dot(byte: u32, v: Vector<i32, Const<4>>) -> i32 {
    let lo = byte & 0x55u32;
    let hi = (byte >> 1u32) & 0x55u32;
    let pos = hi & (lo ^ 0x55u32);
    let neg = (hi ^ 0x55u32) & (lo ^ 0x55u32);
    let both = hi & lo;
    let mut acc = 0i32;
    #[unroll]
    for k in 0..4usize {
        let sh = u32::cast_from(k * 2usize);
        let a = v.extract(k);
        let p = i32::cast_from((pos >> sh) & 1u32);
        let n = i32::cast_from((neg >> sh) & 1u32);
        let t = i32::cast_from((both >> sh) & 1u32);
        acc += (p - n + 2i32 * t) * a;
    }
    acc
}

#[cfg(test)]
mod tests {
    #[test]
    fn masks_match_code_minus_one_for_every_byte() {
        for byte in 0u32..256 {
            let lo = byte & 0x55;
            let hi = (byte >> 1) & 0x55;
            let pos = hi & (lo ^ 0x55);
            let neg = (hi ^ 0x55) & (lo ^ 0x55);
            let both = hi & lo;
            for k in 0..4u32 {
                let sh = k * 2;
                let got = ((pos >> sh) & 1) as i32 - ((neg >> sh) & 1) as i32
                    + 2 * ((both >> sh) & 1) as i32;
                let code = ((byte >> sh) & 3) as i32;
                assert_eq!(got, code - 1, "byte {byte:#x} slot {k}");
            }
        }
    }
}
