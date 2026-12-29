//! Shared `#[cube]` primitives for reading GGML blocks out of a weight
//! tensor the kernels address as 32-bit words.
//!
//! Weight tensors reach the kernels as `&[u32]`, never as bytes: on gfx803 a
//! byte index into a storage buffer lowers to a scalar load plus shift per
//! byte, and the decode path is bandwidth bound, so blocks are read as words.
//! Q4_K (144 B) and Q5_K (176 B) block bases are word aligned by construction;
//! Q6_K (210 B), Q8_0 (34 B), Q4_0 (18 B) and PQ2_0 (34 B) are not, so those formats use
//! [`word_at`]'s funnel shift and callers allocate one spare word past the
//! tensor end.

use cubecl::prelude::*;
use half::f16;

/// The little-endian u32 word at byte offset `off` of a word-addressed
/// buffer. Offsets that are not a multiple of 4 read across two words.
#[cube]
pub fn word_at(w: &[u32], off: usize) -> u32 {
    let wi = off / 4usize;
    let sh = (off % 4usize) * 8usize;
    if sh == 0usize {
        w[wi]
    } else {
        (w[wi] >> u32::cast_from(sh)) | (w[wi + 1usize] << u32::cast_from(32usize - sh))
    }
}

/// IEEE binary16 (GGML's scale type) from its 16 bits.
///
/// Goes through the hardware conversion (`v_cvt_f32_f16` on gfx803) rather
/// than unpacking sign/exponent/mantissa by hand: the software version was a
/// branchy ~15-instruction sequence that ran once per q-word.
#[cube]
pub fn f16_bits_to_f32(bits: u32) -> f32 {
    f32::cast_from(f16::reinterpret(u16::cast_from(bits)))
}

/// The f16 at byte offset `off` (2-byte aligned) as f32.
#[cube]
pub fn f16_word_at(w: &[u32], off: usize) -> f32 {
    let word = word_at(w, off - off % 4usize);
    let bits = (word >> u32::cast_from((off % 4usize) * 8usize)) & 0xFFFFu32;
    f16_bits_to_f32(bits)
}

/// A signed 8-bit block scale from its low 8 bits.
#[cube]
pub fn i8_from_bits(bits: u32) -> f32 {
    let v = bits & 0xFFu32;
    if v >= 128u32 {
        f32::cast_from(v) - 256.0f32
    } else {
        f32::cast_from(v)
    }
}

/// A signed byte `e` (0..4) of a packed Q8_1 activation word.
#[cube]
pub fn q8_f32(word: u32, e: usize) -> f32 {
    i8_from_bits(word >> u32::cast_from(e * 8usize))
}

/// A signed byte `e` (0..4) of a packed Q8_1 activation word, as i32.
#[cube]
pub fn q8_i32(word: u32, e: usize) -> i32 {
    let raw = (word >> u32::cast_from(e * 8usize)) & 0xFFu32;
    if raw >= 128u32 {
        i32::cast_from(raw) - 256i32
    } else {
        i32::cast_from(raw)
    }
}

/// Byte `i` of the 12-byte scale/min table of a Q4_K/Q5_K block, held in the
/// three words `s0..s2`.
#[cube]
fn k4_byte(s0: u32, s1: u32, s2: u32, i: usize) -> u32 {
    let word = if i < 4usize {
        s0
    } else if i < 8usize {
        s1
    } else {
        s2
    };
    let shift = if i < 4usize {
        i
    } else if i < 8usize {
        i - 4usize
    } else {
        i - 8usize
    };
    (word >> u32::cast_from(shift * 8usize)) & 0xFFu32
}

/// `(scale, min)` 6-bit pair `j` (0..8) of a Q4_K/Q5_K block, unpacked from
/// the three words that hold its 12-byte scale/min table.
#[cube]
pub fn k4_scale_min(s0: u32, s1: u32, s2: u32, j: usize) -> (u32, u32) {
    if j < 4usize {
        (
            k4_byte(s0, s1, s2, j) & 63u32,
            k4_byte(s0, s1, s2, j + 4usize) & 63u32,
        )
    } else {
        let sc = (k4_byte(s0, s1, s2, j + 4usize) & 0x0Fu32)
            | ((k4_byte(s0, s1, s2, j - 4usize) >> 6u32) << 4u32);
        let mn =
            (k4_byte(s0, s1, s2, j + 4usize) >> 4u32) | ((k4_byte(s0, s1, s2, j) >> 6u32) << 4u32);
        (sc, mn)
    }
}
