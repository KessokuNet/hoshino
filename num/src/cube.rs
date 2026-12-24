//! Device-side (`#[cube]`) block types, loaders and dequant/dot helpers.
//!
//! Quantized blocks are unpacked from the GGML byte layout into `CubeType`
//! structs (super-scale, super-min, sub-block scales/mins, packed qwords).
//! This is the single implementation of the dequant arithmetic for kernels:
//! the same `#[cube]` source compiles to every cubecl runtime (Vulkan/WGPU
//! here, cubecl-cpu in principle). Plain-Rust code in `blocks.rs` is only
//! the test oracle.
//!
//! Field note: cubecl's `CubeType` derive rejects fixed-size Rust arrays
//! (`[u32; N]`) as struct fields, so unpacked word/scale tables use the
//! runtime `Array<T>` container.

use cubecl::prelude::*;

use crate::blocks::{
    Q4K_DMIN_OFF, Q4K_D_OFF, Q4K_QS_OFF, Q4K_SCALES_OFF, Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0, QK8_0, QK_K,
};

#[cube]
pub fn load_u32_le(b: &[u8], off: usize) -> u32 {
    u32::cast_from(b[off])
        | (u32::cast_from(b[off + 1usize]) << 8u32)
        | (u32::cast_from(b[off + 2usize]) << 16u32)
        | (u32::cast_from(b[off + 3usize]) << 24u32)
}

#[cube]
pub fn load_u16_le(b: &[u8], off: usize) -> u32 {
    u32::cast_from(b[off]) | (u32::cast_from(b[off + 1usize]) << 8u32)
}

#[cube]
pub fn f16_bits_to_f32(bits: u32) -> f32 {
    let sign = (bits >> 15u32) & 1u32;
    let exp = (bits >> 10u32) & 31u32;
    let mant = bits & 1023u32;
    if exp == 0u32 {
        if mant == 0u32 {
            f32::reinterpret(sign << 31u32)
        } else {
            let v = f32::cast_from(mant) * 5.9604645e-8f32;
            if sign == 1u32 {
                -v
            } else {
                v
            }
        }
    } else {
        f32::reinterpret((sign << 31u32) | ((exp + 112u32) << 23u32) | (mant << 13u32))
    }
}

#[cube]
pub fn load_f16(b: &[u8], off: usize) -> f32 {
    f16_bits_to_f32(load_u16_le(b, off))
}

#[cube]
pub fn load_bf16(b: &[u8], off: usize) -> f32 {
    f32::reinterpret(load_u16_le(b, off) << 16u32)
}

#[cube]
pub fn load_i8_at(b: &[u8], off: usize) -> f32 {
    let v = u32::cast_from(b[off]);
    if v >= 128u32 {
        f32::cast_from(v) - 256.0f32
    } else {
        f32::cast_from(v)
    }
}

/// `(scale, min)` 6-bit pair `j` in 0..8 from the 12 packed scale bytes.
#[cube]
pub fn scale_min_k4(b: &[u8], sbase: usize, j: usize) -> (u32, u32) {
    if j < 4usize {
        (
            u32::cast_from(b[sbase + j] & 63u8),
            u32::cast_from(b[sbase + j + 4usize] & 63u8),
        )
    } else {
        let d = u32::cast_from(b[sbase + j + 4usize] & 0x0Fu8)
            | (u32::cast_from(b[sbase + j - 4usize] >> 6u8) << 4u32);
        let m = u32::cast_from(b[sbase + j + 4usize] >> 4u8)
            | (u32::cast_from(b[sbase + j] >> 6u8) << 4u32);
        (d, m)
    }
}

// ---- unpacked block CubeTypes ----

#[derive(CubeType, Clone, Copy)]
pub struct Q4KBlock {
    pub d: f32,
    pub dmin: f32,
    /// 8 sub-block scales (6-bit unpacked).
    pub scales: Array<u32>,
    /// 8 sub-block mins (6-bit unpacked).
    pub mins: Array<u32>,
    /// 32 little-endian u32 words holding the 128 packed nibble bytes.
    pub qs: Array<u32>,
}

#[derive(CubeType, Clone, Copy)]
pub struct Q5KBlock {
    pub d: f32,
    pub dmin: f32,
    pub scales: Array<u32>,
    pub mins: Array<u32>,
    /// 8 u32 words = 32 qh bytes.
    pub qh: Array<u32>,
    /// 32 u32 words = 128 ql bytes.
    pub qs: Array<u32>,
}

#[derive(CubeType, Clone, Copy)]
pub struct Q6KBlock {
    /// d * signed 8-bit scale for each of the 16 sub-blocks (f32, pre-scaled).
    pub scales: Array<f32>,
    /// 32 u32 words = 128 ql bytes.
    pub ql: Array<u32>,
    /// 16 u32 words = 64 qh bytes.
    pub qh: Array<u32>,
}

#[derive(CubeType, Clone, Copy)]
pub struct Q8_0Block {
    pub d: f32,
    /// 8 u32 words = 32 int8 values.
    pub qs: Array<u32>,
}

#[derive(CubeType, Clone, Copy)]
pub struct Q4_0Block {
    pub d: f32,
    /// 4 u32 words = 16 packed nibble bytes.
    pub qs: Array<u32>,
}

#[cube]
pub fn load_q4k(w: &[u8], base: usize) -> Q4KBlock {
    let mut scales = Array::<u32>::new(8usize);
    let mut mins = Array::<u32>::new(8usize);
    let mut qs = Array::<u32>::new(32usize);
    for j in 0..8usize {
        let (sc, m) = scale_min_k4(w, base + Q4K_SCALES_OFF, j);
        scales[j] = sc;
        mins[j] = m;
    }
    for i in 0..32usize {
        qs[i] = load_u32_le(w, base + Q4K_QS_OFF + i * 4usize);
    }
    Q4KBlock {
        d: load_f16(w, base + Q4K_D_OFF),
        dmin: load_f16(w, base + Q4K_DMIN_OFF),
        scales,
        mins,
        qs,
    }
}

#[cube]
pub fn load_q5k(w: &[u8], base: usize) -> Q5KBlock {
    let mut scales = Array::<u32>::new(8usize);
    let mut mins = Array::<u32>::new(8usize);
    let mut qh = Array::<u32>::new(8usize);
    let mut qs = Array::<u32>::new(32usize);
    for j in 0..8usize {
        let (sc, m) = scale_min_k4(w, base + Q4K_SCALES_OFF, j);
        scales[j] = sc;
        mins[j] = m;
    }
    for i in 0..8usize {
        qh[i] = load_u32_le(w, base + 16usize + i * 4usize);
    }
    for i in 0..32usize {
        qs[i] = load_u32_le(w, base + 48usize + i * 4usize);
    }
    Q5KBlock {
        d: load_f16(w, base + Q4K_D_OFF),
        dmin: load_f16(w, base + Q4K_DMIN_OFF),
        scales,
        mins,
        qh,
        qs,
    }
}

#[cube]
pub fn load_q6k(w: &[u8], base: usize) -> Q6KBlock {
    let d = load_f16(w, base + 208usize);
    let mut scales = Array::<f32>::new(16usize);
    let mut ql = Array::<u32>::new(32usize);
    let mut qh = Array::<u32>::new(16usize);
    for j in 0..16usize {
        scales[j] = d * load_i8_at(w, base + 192usize + j);
    }
    for i in 0..32usize {
        ql[i] = load_u32_le(w, base + i * 4usize);
    }
    for i in 0..16usize {
        qh[i] = load_u32_le(w, base + 128usize + i * 4usize);
    }
    Q6KBlock { scales, ql, qh }
}

#[cube]
pub fn load_q8_0(w: &[u8], base: usize) -> Q8_0Block {
    let mut qs = Array::<u32>::new(8usize);
    for i in 0..8usize {
        qs[i] = load_u32_le(w, base + 2usize + i * 4usize);
    }
    Q8_0Block {
        d: load_f16(w, base),
        qs,
    }
}

#[cube]
pub fn load_q4_0(w: &[u8], base: usize) -> Q4_0Block {
    let mut qs = Array::<u32>::new(4usize);
    for i in 0..4usize {
        qs[i] = load_u32_le(w, base + 2usize + i * 4usize);
    }
    Q4_0Block {
        d: load_f16(w, base),
        qs,
    }
}

// ---- dequant element / dot from unpacked blocks ----

#[cube]
fn word_byte(w: u32, byte_idx: usize) -> u8 {
    let shift = 8u32 * u32::cast_from(byte_idx);
    let v: u32 = (w >> shift) & 0xFFu32;
    u8::cast_from(v)
}

#[cube]
pub fn q4k_elem(b: &Q4KBlock, e: usize) -> f32 {
    let g = e / 64usize;
    let rem = e % 64usize;
    let hi = rem >= 32usize;
    let l = rem % 32usize;
    let j = if hi { 2usize * g + 1usize } else { 2usize * g };
    let byte_idx = g * 32usize + l;
    let word = b.qs[byte_idx / 4usize];
    let qb = word_byte(word, byte_idx % 4usize);
    let q = if hi { qb >> 4u8 } else { qb & 0x0Fu8 };
    let d0 = b.d * f32::cast_from(b.scales[j]);
    let m0 = b.dmin * f32::cast_from(b.mins[j]);
    d0 * f32::cast_from(q) - m0
}

#[cube]
pub fn q5k_elem(b: &Q5KBlock, e: usize) -> f32 {
    let g = e / 64usize;
    let rem = e % 64usize;
    let hi = rem >= 32usize;
    let l = rem % 32usize;
    let j = if hi { 2usize * g + 1usize } else { 2usize * g };
    let byte_idx = g * 32usize + l;
    let word = b.qs[byte_idx / 4usize];
    let qb = word_byte(word, byte_idx % 4usize);
    let qhw = b.qh[l / 4usize];
    let qh = word_byte(qhw, l % 4usize);
    let mut q = if hi {
        u32::cast_from(qb >> 4u8)
    } else {
        u32::cast_from(qb & 0x0Fu8)
    };
    let bit = if hi {
        1u32 << (2u32 * u32::cast_from(g) + 1u32)
    } else {
        1u32 << (2u32 * u32::cast_from(g))
    };
    if (u32::cast_from(qh) & bit) != 0u32 {
        q += 16u32;
    }
    let d0 = b.d * f32::cast_from(b.scales[j]);
    let m0 = b.dmin * f32::cast_from(b.mins[j]);
    d0 * f32::cast_from(q) - m0
}

#[cube]
pub fn q6k_elem(b: &Q6KBlock, e: usize) -> f32 {
    let h = e / 128usize;
    let l2 = e % 128usize;
    let g = l2 / 32usize;
    let within = l2 % 32usize;
    let ql_off = if (g == 1usize) || (g == 3usize) { 32usize } else { 0usize };
    let ql_idx = h * 64usize + within + ql_off;
    let ql_word = b.ql[ql_idx / 4usize];
    let ql = word_byte(ql_word, ql_idx % 4usize);
    let nib = if (g == 0usize) || (g == 1usize) { ql & 0x0Fu8 } else { ql >> 4u8 };
    let qh_idx = h * 32usize + within;
    let qh_word = b.qh[qh_idx / 4usize];
    let qh = word_byte(qh_word, qh_idx % 4usize);
    let qv = u32::cast_from(nib) | (((u32::cast_from(qh) >> (2u32 * u32::cast_from(g))) & 3u32) << 4u32);
    let is = within / 16usize;
    let sc_idx = h * 8usize + is + g * 2usize;
    b.scales[sc_idx] * (f32::cast_from(qv) - 32.0f32)
}

#[cube]
pub fn q8_0_elem(b: &Q8_0Block, e: usize) -> f32 {
    let word = b.qs[e / 4usize];
    let byte = word_byte(word, e % 4usize);
    let v = u32::cast_from(byte);
    let sv = if v >= 128u32 { f32::cast_from(v) - 256.0f32 } else { f32::cast_from(v) };
    b.d * sv
}

#[cube]
pub fn q4_0_elem(b: &Q4_0Block, e: usize) -> f32 {
    let byte_idx = e % 16usize;
    let word = b.qs[byte_idx / 4usize];
    let q = word_byte(word, byte_idx % 4usize);
    let v = if e < 16usize {
        u32::cast_from(q & 0x0Fu8)
    } else {
        u32::cast_from(q >> 4u8)
    };
    let sv = if v > 7u32 { f32::cast_from(v) - 16.0f32 } else { f32::cast_from(v) };
    b.d * sv
}

#[cube]
pub fn q4k_block_dot(b: &Q4KBlock, x: &[f32], xbase: usize) -> f32 {
    let mut acc = 0.0f32;
    for e in 0..QK_K {
        acc += q4k_elem(b, e) * x[xbase + e];
    }
    acc
}

#[cube]
pub fn q5k_block_dot(b: &Q5KBlock, x: &[f32], xbase: usize) -> f32 {
    let mut acc = 0.0f32;
    for e in 0..QK_K {
        acc += q5k_elem(b, e) * x[xbase + e];
    }
    acc
}

#[cube]
pub fn q6k_block_dot(b: &Q6KBlock, x: &[f32], xbase: usize) -> f32 {
    let mut acc = 0.0f32;
    for e in 0..QK_K {
        acc += q6k_elem(b, e) * x[xbase + e];
    }
    acc
}

#[cube]
pub fn q8_0_block_dot(b: &Q8_0Block, x: &[f32], xbase: usize) -> f32 {
    let mut acc = 0.0f32;
    for e in 0..QK8_0 {
        acc += q8_0_elem(b, e) * x[xbase + e];
    }
    acc
}

/// Comptime block sizes for callers that dispatch on GGML kind.
pub const BLOCK_BYTES: [usize; 5] = [
    Q4_K_BLOCK_BYTES,
    Q5_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
    QK4_0,
];
