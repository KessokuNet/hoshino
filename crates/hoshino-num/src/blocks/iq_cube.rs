//! Device-side IQ decode-and-dot for the fused matvec.
//!
//! Each 256-element IQ block is eight 32-element chunks; a lane owns one
//! chunk and dots it against the Q8 activation vectors. The lookup tables
//! are passed as buffers so the kernels never embed large constants,
//! matching how the Elastic base table reaches its kernel.

use cubecl::prelude::*;

use crate::cube::{f16_bits_to_f32, f16_word_at, q8_f32, word_at};

#[cube]
fn iq_byte(w: &[u32], off: usize) -> u32 {
    word_at(w, off) & 0xFFu32
}

#[cube]
fn iq_u16(w: &[u32], off: usize) -> u32 {
    word_at(w, off) & 0xFFFFu32
}

#[cube]
fn word_at_s(w: &Shared<[u32]>, off: usize) -> u32 {
    let wi = off / 4usize;
    let sh = (off % 4usize) * 8usize;
    if sh == 0usize {
        w[wi]
    } else {
        (w[wi] >> u32::cast_from(sh)) | (w[wi + 1usize] << u32::cast_from(32usize - sh))
    }
}

#[cube]
fn iq_byte_s(w: &Shared<[u32]>, off: usize) -> u32 {
    word_at_s(w, off) & 0xFFu32
}

#[cube]
pub fn iq2_xxs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
    signs: &Shared<[u32]>,
) -> f32 {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let a0 = word_at(w, qs + chunk * 8usize);
    let a1 = word_at(w, qs + chunk * 8usize + 4usize);
    let db = d * (0.5f32 + f32::cast_from(a1 >> 28u32)) * 0.25f32;
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    for l in 0..4usize {
        let idx = usize::cast_from((a0 >> u32::cast_from(l * 8usize)) & 0xFFu32);
        let si = usize::cast_from((a1 >> u32::cast_from(l * 7usize)) & 127u32);
        let s = iq_byte_s(signs, si);
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let v0 = y[yb + l * 2usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (lo >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn =
                f32::reinterpret(0x3F80_0000u32 | (((s >> u32::cast_from(e)) & 1u32) << 31u32));
            acc += f32::cast_from(byte) * sgn * q8_f32(v0, e);
        }
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = f32::reinterpret(
                0x3F80_0000u32 | (((s >> u32::cast_from(e + 4usize)) & 1u32) << 31u32),
            );
            acc += f32::cast_from(byte) * sgn * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq2_xs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
    signs: &Shared<[u32]>,
) -> f32 {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let sc = iq_byte(w, base + 66usize + chunk);
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    for l in 0..4usize {
        let q = iq_u16(w, qs + chunk * 8usize + l * 2usize);
        let idx = usize::cast_from(q & 511u32);
        let si = usize::cast_from((q >> 9u32) & 127u32);
        let s = iq_byte_s(signs, si);
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let db = if l < 2usize { db0 } else { db1 };
        let v0 = y[yb + l * 2usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (lo >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = if ((s >> u32::cast_from(e)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += db * f32::cast_from(byte) * sgn * q8_f32(v0, e);
        }
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = if ((s >> u32::cast_from(e + 4usize)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += db * f32::cast_from(byte) * sgn * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq2_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
) -> f32 {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let qh = iq_byte(w, base + 66usize + chunk);
    let sc = iq_byte(w, base + 74usize + chunk);
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    // The chunk's 4 code bytes and 4 sign bytes each sit in one word.
    let qwords = word_at(w, qs + chunk * 4usize);
    let swords = word_at(w, base + 34usize + chunk * 4usize);
    for l in 0..4usize {
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | ((qh << u32::cast_from(8usize - 2usize * l)) & 0x300u32));
        let s = (swords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let db = if l < 2usize { db0 } else { db1 };
        let v0 = y[yb + l * 2usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (lo >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = if ((s >> u32::cast_from(e)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += db * f32::cast_from(byte) * sgn * q8_f32(v0, e);
        }
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = if ((s >> u32::cast_from(e + 4usize)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += db * f32::cast_from(byte) * sgn * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq3_xxs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
    signs: &Shared<[u32]>,
) -> f32 {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let aux = word_at(w, base + 66usize + chunk * 4usize);
    let db = d * (0.5f32 + f32::cast_from(aux >> 28u32)) * 0.5f32;
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    for l in 0..4usize {
        let si = usize::cast_from((aux >> u32::cast_from(l * 7usize)) & 127u32);
        let s = iq_byte_s(signs, si);
        let qq = iq_u16(w, qs + chunk * 8usize + 2usize * l);
        let i1 = usize::cast_from(qq & 0xFFu32);
        let i2 = usize::cast_from(qq >> 8u32);
        let g1 = grid[i1];
        let g2 = grid[i2];
        let v0 = y[yb + l * 2usize];
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let b1 = (g1 >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let b2 = (g2 >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let s1 = if ((s >> u32::cast_from(e)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            let s2 = if ((s >> u32::cast_from(e + 4usize)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += f32::cast_from(b1) * s1 * q8_f32(v0, e)
                + f32::cast_from(b2) * s2 * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq3_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
) -> f32 {
    let d = f16_word_at(w, base);
    let sc = iq_byte(w, base + 106usize + chunk / 2usize);
    let db = if chunk.is_multiple_of(2usize) {
        d * (1.0f32 + 2.0f32 * f32::cast_from(sc & 0x0Fu32))
    } else {
        d * (1.0f32 + 2.0f32 * f32::cast_from(sc >> 4u32))
    };
    let h = iq_byte(w, base + 66usize + chunk);
    let qsi = base + 2usize + chunk * 8usize;
    let sgn_base = base + 74usize + chunk * 4usize;
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    // The chunk's 4 sign bytes are one word; each l's two code bytes are one
    // u16 read. One word_at per 2-4 bytes instead of per byte.
    let masks = word_at(w, sgn_base);
    for l in 0..4usize {
        let qq = iq_u16(w, qsi + 2usize * l);
        let q1 = qq & 0xFFu32;
        let q2 = qq >> 8u32;
        let i1 = usize::cast_from(q1 | ((h << u32::cast_from(8usize - 2usize * l)) & 256u32));
        let i2 = usize::cast_from(q2 | ((h << u32::cast_from(7usize - 2usize * l)) & 256u32));
        let g1 = grid[i1];
        let g2 = grid[i2];
        let mask = (masks >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let v0 = y[yb + l * 2usize];
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let b1 = (g1 >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let b2 = (g2 >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let s1 = if ((mask >> u32::cast_from(e)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            let s2 = if ((mask >> u32::cast_from(e + 4usize)) & 1u32) != 0u32 {
                -1.0f32
            } else {
                1.0f32
            };
            acc += f32::cast_from(b1) * s1 * q8_f32(v0, e)
                + f32::cast_from(b2) * s2 * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq1_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
) -> f32 {
    let d = f16_word_at(w, base);
    let hw = iq_u16(w, base + 34usize + 2usize * chunk);
    let dl = d * (2.0f32 * f32::cast_from((hw >> 12u32) & 7u32) + 1.0f32);
    let delta = if (hw & 0x8000u32) != 0u32 {
        -0.125f32
    } else {
        0.125f32
    };
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    let qwords = word_at(w, base + 2usize + chunk * 4usize);
    for l in 0..4usize {
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | (((hw >> u32::cast_from(3usize * l)) & 7u32) << 8u32));
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let v0 = y[yb + l * 2usize];
        #[unroll]
        for e in 0..4usize {
            let raw = (lo >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let signed = if raw >= 128u32 {
                f32::cast_from(raw) - 256.0f32
            } else {
                f32::cast_from(raw)
            };
            acc += dl * (signed + delta) * q8_f32(v0, e);
        }
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let raw = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let signed = if raw >= 128u32 {
                f32::cast_from(raw) - 256.0f32
            } else {
                f32::cast_from(raw)
            };
            acc += dl * (signed + delta) * q8_f32(v1, e);
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
fn iq1_m_8(
    idx: usize,
    dl: f32,
    delta: f32,
    grid: &[u32],
    y: &[u32],
    yb: usize,
    l: usize,
) -> f32 {
    let lo = grid[idx * 2usize];
    let hi = grid[idx * 2usize + 1usize];
    let v0 = y[yb + l * 2usize];
    let v1 = y[yb + l * 2usize + 1usize];
    let mut acc = 0.0f32;
    #[unroll]
    for e in 0..4usize {
        let raw0 = (lo >> u32::cast_from(e * 8usize)) & 0xFFu32;
        let s0 = if raw0 >= 128u32 {
            f32::cast_from(raw0) - 256.0f32
        } else {
            f32::cast_from(raw0)
        };
        acc += dl * (s0 + delta) * q8_f32(v0, e);
        let raw1 = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
        let s1 = if raw1 >= 128u32 {
            f32::cast_from(raw1) - 256.0f32
        } else {
            f32::cast_from(raw1)
        };
        acc += dl * (s1 + delta) * q8_f32(v1, e);
    }
    acc
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq1_m_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
) -> f32 {
    let s0 = word_at(w, base + 48usize);
    let s1 = word_at(w, base + 52usize);
    let sc0 = s0 & 0xFFFFu32;
    let sc1 = s0 >> 16u32;
    let sc2 = s1 & 0xFFFFu32;
    let sc3 = s1 >> 16u32;
    let d_bits = (sc0 >> 12u32)
        | ((sc1 >> 8u32) & 0x00F0u32)
        | ((sc2 >> 4u32) & 0x0F00u32)
        | (sc3 & 0xF000u32);
    let d = f16_bits_to_f32(d_bits);
    let sc = if chunk < 2usize {
        sc0
    } else if chunk < 4usize {
        sc1
    } else if chunk < 6usize {
        sc2
    } else {
        sc3
    };
    let sh = if chunk % 2usize == 0usize {
        0u32
    } else {
        6u32
    };
    let dl1 = d * (2.0f32 * f32::cast_from((sc >> sh) & 7u32) + 1.0f32);
    let dl2 = d * (2.0f32 * f32::cast_from((sc >> (sh + 3u32)) & 7u32) + 1.0f32);
    let qw = word_at(w, base + chunk * 4usize);
    let qh = word_at(w, base + 32usize + chunk * 2usize);
    let h0 = qh & 0xFFu32;
    let h1 = (qh >> 8u32) & 0xFFu32;
    let idx0 = usize::cast_from((qw & 0xFFu32) | ((h0 << 8u32) & 0x700u32));
    let idx1 = usize::cast_from(((qw >> 8u32) & 0xFFu32) | ((h0 << 4u32) & 0x700u32));
    let idx2 = usize::cast_from(((qw >> 16u32) & 0xFFu32) | ((h1 << 8u32) & 0x700u32));
    let idx3 = usize::cast_from((qw >> 24u32) | ((h1 << 4u32) & 0x700u32));
    let d0 = if (h0 & 0x08u32) != 0u32 { -0.125f32 } else { 0.125f32 };
    let d1 = if (h0 & 0x80u32) != 0u32 { -0.125f32 } else { 0.125f32 };
    let d2 = if (h1 & 0x08u32) != 0u32 { -0.125f32 } else { 0.125f32 };
    let d3 = if (h1 & 0x80u32) != 0u32 { -0.125f32 } else { 0.125f32 };
    let yb = xbase / 4usize;
    let acc = iq1_m_8(idx0, dl1, d0, grid, y, yb, 0usize)
        + iq1_m_8(idx1, dl1, d1, grid, y, yb, 1usize)
        + iq1_m_8(idx2, dl2, d2, grid, y, yb, 2usize)
        + iq1_m_8(idx3, dl2, d3, grid, y, yb, 3usize);
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq4_xs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    vals: &Shared<[f32]>,
) -> f32 {
    let d = f16_word_at(w, base);
    let sc_h = iq_u16(w, base + 2usize);
    let sc_l = iq_byte(w, base + 4usize + chunk / 2usize);
    let lo_nib = sc_l & 0x0Fu32;
    let hi_nib = sc_l >> 4u32;
    let nib = if chunk.is_multiple_of(2usize) {
        lo_nib
    } else {
        hi_nib
    };
    let ls = nib | (((sc_h >> u32::cast_from(2usize * chunk)) & 3u32) << 4u32);
    let dl = d * (f32::cast_from(ls) - 32.0f32);
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    // A chunk's 16 nibble bytes are four aligned 32-bit words; one word load
    // per 4 bytes instead of per-byte word_at (the block stride, 136 B, is
    // word-aligned).
    let qoff = base + 8usize + chunk * 16usize;
    for j in 0..4usize {
        let vlo = y[yb + j];
        let vhi = y[yb + 4usize + j];
        let wj = word_at(w, qoff + j * 4usize);
        #[unroll]
        for e in 0..4usize {
            let b = (wj >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let lo = vals[usize::cast_from(b & 0x0Fu32)];
            let hi = vals[usize::cast_from(b >> 4u32)];
            acc += dl * (lo * q8_f32(vlo, e) + hi * q8_f32(vhi, e));
        }
    }
    ys[xbase / 32usize] * acc
}

/// Four-token tile forms: the weight chunk is decoded once into integer
/// codes and dotted against every live token's Q8 activation vector with
/// integer multiply-add, matching the Q4_K tile's path (IQ decode in f32 was
/// ~95 GFLOPS against Q4_K's ~460). The `xb*` arguments are the four token
/// activations' element offsets in `y`.

#[cube]
fn iq_code(byte: u32, neg: u32) -> i32 {
    let v = i32::cast_from(byte);
    if neg != 0u32 { -v } else { v }
}

/// Dot of 8 signed weight codes with four tokens' Q8 vectors: `c0..c3` pair
/// with the four lanes of `y[a*]` and `c4..c7` with `y[b*]`.
#[cube]
fn pack_i8x4(c0: i32, c1: i32, c2: i32, c3: i32) -> i32 {
    let w = (u32::cast_from(c0) & 0xFFu32)
        | ((u32::cast_from(c1) & 0xFFu32) << 8u32)
        | ((u32::cast_from(c2) & 0xFFu32) << 16u32)
        | ((u32::cast_from(c3) & 0xFFu32) << 24u32);
    i32::cast_from(w)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn dot8_i32x4(
    c0: i32,
    c1: i32,
    c2: i32,
    c3: i32,
    c4: i32,
    c5: i32,
    c6: i32,
    c7: i32,
    y: &[u32],
    a0: usize,
    b0: usize,
    a1: usize,
    b1: usize,
    a2: usize,
    b2: usize,
    a3: usize,
    b3: usize,
) -> (i32, i32, i32, i32) {
    let cw0 = pack_i8x4(c0, c1, c2, c3);
    let cw1 = pack_i8x4(c4, c5, c6, c7);
    let s0 = dp4a(cw0, i32::cast_from(y[a0]), 0i32)
        + dp4a(cw1, i32::cast_from(y[b0]), 0i32);
    let s1 = dp4a(cw0, i32::cast_from(y[a1]), 0i32)
        + dp4a(cw1, i32::cast_from(y[b1]), 0i32);
    let s2 = dp4a(cw0, i32::cast_from(y[a2]), 0i32)
        + dp4a(cw1, i32::cast_from(y[b2]), 0i32);
    let s3 = dp4a(cw0, i32::cast_from(y[a3]), 0i32)
        + dp4a(cw1, i32::cast_from(y[b3]), 0i32);
    (s0, s1, s2, s3)
}

/// Eight byte codes of two grid words with their sign bits (bits 0..3 for
/// `lo`'s bytes, 4..7 for `hi`'s).
#[cube]
#[allow(clippy::too_many_arguments)]
fn dot_bytes_signed(
    lo: u32,
    hi: u32,
    s: u32,
    y: &[u32],
    a0: usize,
    b0: usize,
    a1: usize,
    b1: usize,
    a2: usize,
    b2: usize,
    a3: usize,
    b3: usize,
) -> (i32, i32, i32, i32) {
    let c0 = iq_code(lo & 0xFFu32, s & 1u32);
    let c1 = iq_code((lo >> 8u32) & 0xFFu32, s & 2u32);
    let c2 = iq_code((lo >> 16u32) & 0xFFu32, s & 4u32);
    let c3 = iq_code(lo >> 24u32, s & 8u32);
    let c4 = iq_code(hi & 0xFFu32, s & 16u32);
    let c5 = iq_code((hi >> 8u32) & 0xFFu32, s & 32u32);
    let c6 = iq_code((hi >> 16u32) & 0xFFu32, s & 64u32);
    let c7 = iq_code(hi >> 24u32, s & 128u32);
    dot8_i32x4(
        c0, c1, c2, c3, c4, c5, c6, c7, y, a0, b0, a1, b1, a2, b2, a3, b3,
    )
}

#[cube]
fn iq1_code(raw: u32, d: i32) -> i32 {
    let v = if raw >= 128u32 {
        i32::cast_from(raw) - 256i32
    } else {
        i32::cast_from(raw)
    };
    v * 8i32 + d
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn dot_bytes_iq1(
    lo: u32,
    hi: u32,
    d: i32,
    y: &[u32],
    a0: usize,
    b0: usize,
    a1: usize,
    b1: usize,
    a2: usize,
    b2: usize,
    a3: usize,
    b3: usize,
) -> (i32, i32, i32, i32) {
    let c0 = iq1_code(lo & 0xFFu32, d);
    let c1 = iq1_code((lo >> 8u32) & 0xFFu32, d);
    let c2 = iq1_code((lo >> 16u32) & 0xFFu32, d);
    let c3 = iq1_code(lo >> 24u32, d);
    let c4 = iq1_code(hi & 0xFFu32, d);
    let c5 = iq1_code((hi >> 8u32) & 0xFFu32, d);
    let c6 = iq1_code((hi >> 16u32) & 0xFFu32, d);
    let c7 = iq1_code(hi >> 24u32, d);
    dot8_i32x4(
        c0, c1, c2, c3, c4, c5, c6, c7, y, a0, b0, a1, b1, a2, b2, a3, b3,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn dot_bytes_nibbles(
    wj: u32,
    vals: &[f32],
    y: &[u32],
    a0: usize,
    b0: usize,
    a1: usize,
    b1: usize,
    a2: usize,
    b2: usize,
    a3: usize,
    b3: usize,
) -> (i32, i32, i32, i32) {
    let c0 = i32::cast_from(vals[usize::cast_from(wj & 0x0Fu32)]);
    let c1 = i32::cast_from(vals[usize::cast_from((wj >> 8u32) & 0x0Fu32)]);
    let c2 = i32::cast_from(vals[usize::cast_from((wj >> 16u32) & 0x0Fu32)]);
    let c3 = i32::cast_from(vals[usize::cast_from((wj >> 24u32) & 0x0Fu32)]);
    let c4 = i32::cast_from(vals[usize::cast_from((wj >> 4u32) & 0x0Fu32)]);
    let c5 = i32::cast_from(vals[usize::cast_from((wj >> 12u32) & 0x0Fu32)]);
    let c6 = i32::cast_from(vals[usize::cast_from((wj >> 20u32) & 0x0Fu32)]);
    let c7 = i32::cast_from(vals[usize::cast_from(wj >> 28u32)]);
    dot8_i32x4(
        c0, c1, c2, c3, c4, c5, c6, c7, y, a0, b0, a1, b1, a2, b2, a3, b3,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq2_xxs_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
    signs: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let a0 = word_at(w, qs + chunk * 8usize);
    let a1 = word_at(w, qs + chunk * 8usize + 4usize);
    let db = d * (0.5f32 + f32::cast_from(a1 >> 28u32)) * 0.25f32;
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut t0 = 0i32;
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t3 = 0i32;
    #[unroll]
    for l in 0..4usize {
        let idx = usize::cast_from((a0 >> u32::cast_from(l * 8usize)) & 0xFFu32);
        let si = usize::cast_from((a1 >> u32::cast_from(l * 7usize)) & 127u32);
        let s = iq_byte(signs, si);
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_signed(
            lo,
            hi,
            s,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    (
        ys[xb0 / 32usize] * db * f32::cast_from(t0),
        ys[xb1 / 32usize] * db * f32::cast_from(t1),
        ys[xb2 / 32usize] * db * f32::cast_from(t2),
        ys[xb3 / 32usize] * db * f32::cast_from(t3),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq2_xs_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
    signs: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let sc = iq_byte(w, base + 66usize + chunk);
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    #[unroll]
    for l in 0..4usize {
        let q = iq_u16(w, qs + chunk * 8usize + l * 2usize);
        let idx = usize::cast_from(q & 511u32);
        let si = usize::cast_from((q >> 9u32) & 127u32);
        let s = iq_byte(signs, si);
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let db = if l < 2usize { db0 } else { db1 };
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_signed(
            lo,
            hi,
            s,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        acc0 += db * f32::cast_from(p0);
        acc1 += db * f32::cast_from(p1);
        acc2 += db * f32::cast_from(p2);
        acc3 += db * f32::cast_from(p3);
    }
    (
        ys[xb0 / 32usize] * acc0,
        ys[xb1 / 32usize] * acc1,
        ys[xb2 / 32usize] * acc2,
        ys[xb3 / 32usize] * acc3,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq3_xxs_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
    signs: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let aux = word_at(w, base + 66usize + chunk * 4usize);
    let db = d * (0.5f32 + f32::cast_from(aux >> 28u32)) * 0.5f32;
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut t0 = 0i32;
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t3 = 0i32;
    #[unroll]
    for l in 0..4usize {
        let si = usize::cast_from((aux >> u32::cast_from(l * 7usize)) & 127u32);
        let s = iq_byte(signs, si);
        let qq = iq_u16(w, qs + chunk * 8usize + 2usize * l);
        let i1 = usize::cast_from(qq & 0xFFu32);
        let i2 = usize::cast_from(qq >> 8u32);
        let g1 = grid[i1];
        let g2 = grid[i2];
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_signed(
            g1,
            g2,
            s,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    (
        ys[xb0 / 32usize] * db * f32::cast_from(t0),
        ys[xb1 / 32usize] * db * f32::cast_from(t1),
        ys[xb2 / 32usize] * db * f32::cast_from(t2),
        ys[xb3 / 32usize] * db * f32::cast_from(t3),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq3_s_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let sc = iq_byte(w, base + 106usize + chunk / 2usize);
    let db = if chunk.is_multiple_of(2usize) {
        d * (1.0f32 + 2.0f32 * f32::cast_from(sc & 0x0Fu32))
    } else {
        d * (1.0f32 + 2.0f32 * f32::cast_from(sc >> 4u32))
    };
    let h = iq_byte(w, base + 66usize + chunk);
    let qsi = base + 2usize + chunk * 8usize;
    let sgn_base = base + 74usize + chunk * 4usize;
    let masks = word_at(w, sgn_base);
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut t0 = 0i32;
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t3 = 0i32;
    #[unroll]
    for l in 0..4usize {
        let qq = iq_u16(w, qsi + 2usize * l);
        let q1 = qq & 0xFFu32;
        let q2 = qq >> 8u32;
        let i1 = usize::cast_from(q1 | ((h << u32::cast_from(8usize - 2usize * l)) & 256u32));
        let i2 = usize::cast_from(q2 | ((h << u32::cast_from(7usize - 2usize * l)) & 256u32));
        let g1 = grid[i1];
        let g2 = grid[i2];
        let mask = (masks >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_signed(
            g1,
            g2,
            mask,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    (
        ys[xb0 / 32usize] * db * f32::cast_from(t0),
        ys[xb1 / 32usize] * db * f32::cast_from(t1),
        ys[xb2 / 32usize] * db * f32::cast_from(t2),
        ys[xb3 / 32usize] * db * f32::cast_from(t3),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq1_s_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let hw = iq_u16(w, base + 34usize + 2usize * chunk);
    let dl = d * (2.0f32 * f32::cast_from((hw >> 12u32) & 7u32) + 1.0f32);
    let dbit = if (hw & 0x8000u32) != 0u32 {
        -1i32
    } else {
        1i32
    };
    let qwords = word_at(w, base + 2usize + chunk * 4usize);
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut t0 = 0i32;
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t3 = 0i32;
    #[unroll]
    for l in 0..4usize {
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | (((hw >> u32::cast_from(3usize * l)) & 7u32) << 8u32));
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_iq1(
            lo,
            hi,
            dbit,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    let s = dl * 0.125f32;
    (
        ys[xb0 / 32usize] * s * f32::cast_from(t0),
        ys[xb1 / 32usize] * s * f32::cast_from(t1),
        ys[xb2 / 32usize] * s * f32::cast_from(t2),
        ys[xb3 / 32usize] * s * f32::cast_from(t3),
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq1_m_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
) -> (f32, f32, f32, f32) {
    let s0 = word_at(w, base + 48usize);
    let s1 = word_at(w, base + 52usize);
    let sc0 = s0 & 0xFFFFu32;
    let sc1 = s0 >> 16u32;
    let sc2 = s1 & 0xFFFFu32;
    let sc3 = s1 >> 16u32;
    let d_bits = (sc0 >> 12u32)
        | ((sc1 >> 8u32) & 0x00F0u32)
        | ((sc2 >> 4u32) & 0x0F00u32)
        | (sc3 & 0xF000u32);
    let d = f16_bits_to_f32(d_bits);
    let sc = if chunk < 2usize {
        sc0
    } else if chunk < 4usize {
        sc1
    } else if chunk < 6usize {
        sc2
    } else {
        sc3
    };
    let sh = if chunk % 2usize == 0usize {
        0u32
    } else {
        6u32
    };
    let dl1 = d * (2.0f32 * f32::cast_from((sc >> sh) & 7u32) + 1.0f32);
    let dl2 = d * (2.0f32 * f32::cast_from((sc >> (sh + 3u32)) & 7u32) + 1.0f32);
    let m0 = dl1 * 0.125f32;
    let m2 = dl2 * 0.125f32;
    let qw = word_at(w, base + chunk * 4usize);
    let qh = word_at(w, base + 32usize + chunk * 2usize);
    let h0 = qh & 0xFFu32;
    let h1 = (qh >> 8u32) & 0xFFu32;
    let idx0 = usize::cast_from((qw & 0xFFu32) | ((h0 << 8u32) & 0x700u32));
    let idx1 = usize::cast_from(((qw >> 8u32) & 0xFFu32) | ((h0 << 4u32) & 0x700u32));
    let idx2 = usize::cast_from(((qw >> 16u32) & 0xFFu32) | ((h1 << 8u32) & 0x700u32));
    let idx3 = usize::cast_from((qw >> 24u32) | ((h1 << 4u32) & 0x700u32));
    let n0 = if (h0 & 0x08u32) != 0u32 { -1i32 } else { 1i32 };
    let n1 = if (h0 & 0x80u32) != 0u32 { -1i32 } else { 1i32 };
    let n2 = if (h1 & 0x08u32) != 0u32 { -1i32 } else { 1i32 };
    let n3 = if (h1 & 0x80u32) != 0u32 { -1i32 } else { 1i32 };
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let (p0, p1, p2, p3) = dot_bytes_iq1(
        grid[idx0 * 2usize],
        grid[idx0 * 2usize + 1usize],
        n0,
        y,
        yb0,
        yb0 + 1usize,
        yb1,
        yb1 + 1usize,
        yb2,
        yb2 + 1usize,
        yb3,
        yb3 + 1usize,
    );
    let mut a0 = m0 * f32::cast_from(p0);
    let mut a1 = m0 * f32::cast_from(p1);
    let mut a2 = m0 * f32::cast_from(p2);
    let mut a3 = m0 * f32::cast_from(p3);
    let (p0, p1, p2, p3) = dot_bytes_iq1(
        grid[idx1 * 2usize],
        grid[idx1 * 2usize + 1usize],
        n1,
        y,
        yb0 + 2usize,
        yb0 + 3usize,
        yb1 + 2usize,
        yb1 + 3usize,
        yb2 + 2usize,
        yb2 + 3usize,
        yb3 + 2usize,
        yb3 + 3usize,
    );
    a0 += m0 * f32::cast_from(p0);
    a1 += m0 * f32::cast_from(p1);
    a2 += m0 * f32::cast_from(p2);
    a3 += m0 * f32::cast_from(p3);
    let (p0, p1, p2, p3) = dot_bytes_iq1(
        grid[idx2 * 2usize],
        grid[idx2 * 2usize + 1usize],
        n2,
        y,
        yb0 + 4usize,
        yb0 + 5usize,
        yb1 + 4usize,
        yb1 + 5usize,
        yb2 + 4usize,
        yb2 + 5usize,
        yb3 + 4usize,
        yb3 + 5usize,
    );
    a0 += m2 * f32::cast_from(p0);
    a1 += m2 * f32::cast_from(p1);
    a2 += m2 * f32::cast_from(p2);
    a3 += m2 * f32::cast_from(p3);
    let (p0, p1, p2, p3) = dot_bytes_iq1(
        grid[idx3 * 2usize],
        grid[idx3 * 2usize + 1usize],
        n3,
        y,
        yb0 + 6usize,
        yb0 + 7usize,
        yb1 + 6usize,
        yb1 + 7usize,
        yb2 + 6usize,
        yb2 + 7usize,
        yb3 + 6usize,
        yb3 + 7usize,
    );
    a0 += m2 * f32::cast_from(p0);
    a1 += m2 * f32::cast_from(p1);
    a2 += m2 * f32::cast_from(p2);
    a3 += m2 * f32::cast_from(p3);
    (
        ys[xb0 / 32usize] * a0,
        ys[xb1 / 32usize] * a1,
        ys[xb2 / 32usize] * a2,
        ys[xb3 / 32usize] * a3,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq2_s_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    grid: &[u32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let qs = base + 2usize;
    let qh = iq_byte(w, base + 66usize + chunk);
    let sc = iq_byte(w, base + 74usize + chunk);
    let db0 = d * (0.5f32 + f32::cast_from(sc & 0x0Fu32)) * 0.25f32;
    let db1 = d * (0.5f32 + f32::cast_from(sc >> 4u32)) * 0.25f32;
    let qwords = word_at(w, qs + chunk * 4usize);
    let swords = word_at(w, base + 34usize + chunk * 4usize);
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    #[unroll]
    for l in 0..4usize {
        let qb = (qwords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let idx = usize::cast_from(qb | ((qh << u32::cast_from(8usize - 2usize * l)) & 0x300u32));
        let s = (swords >> u32::cast_from(l * 8usize)) & 0xFFu32;
        let lo = grid[idx * 2usize];
        let hi = grid[idx * 2usize + 1usize];
        let db = if l < 2usize { db0 } else { db1 };
        let o = l * 2usize;
        let (p0, p1, p2, p3) = dot_bytes_signed(
            lo,
            hi,
            s,
            y,
            yb0 + o,
            yb0 + o + 1usize,
            yb1 + o,
            yb1 + o + 1usize,
            yb2 + o,
            yb2 + o + 1usize,
            yb3 + o,
            yb3 + o + 1usize,
        );
        acc0 += db * f32::cast_from(p0);
        acc1 += db * f32::cast_from(p1);
        acc2 += db * f32::cast_from(p2);
        acc3 += db * f32::cast_from(p3);
    }
    (
        ys[xb0 / 32usize] * acc0,
        ys[xb1 / 32usize] * acc1,
        ys[xb2 / 32usize] * acc2,
        ys[xb3 / 32usize] * acc3,
    )
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub fn iq4_xs_chunk4(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[u32],
    ys: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    vals: &[f32],
) -> (f32, f32, f32, f32) {
    let d = f16_word_at(w, base);
    let sc_h = iq_u16(w, base + 2usize);
    let sc_l = iq_byte(w, base + 4usize + chunk / 2usize);
    let lo_nib = sc_l & 0x0Fu32;
    let hi_nib = sc_l >> 4u32;
    let nib = if chunk.is_multiple_of(2usize) {
        lo_nib
    } else {
        hi_nib
    };
    let ls = nib | (((sc_h >> u32::cast_from(2usize * chunk)) & 3u32) << 4u32);
    let dl = d * (f32::cast_from(ls) - 32.0f32);
    let yb0 = xb0 / 4usize;
    let yb1 = xb1 / 4usize;
    let yb2 = xb2 / 4usize;
    let yb3 = xb3 / 4usize;
    let mut t0 = 0i32;
    let mut t1 = 0i32;
    let mut t2 = 0i32;
    let mut t3 = 0i32;
    let qoff = base + 8usize + chunk * 16usize;
    #[unroll]
    for j in 0..4usize {
        let wj = word_at(w, qoff + j * 4usize);
        let (p0, p1, p2, p3) = dot_bytes_nibbles(
            wj,
            vals,
            y,
            yb0 + j,
            yb0 + 4usize + j,
            yb1 + j,
            yb1 + 4usize + j,
            yb2 + j,
            yb2 + 4usize + j,
            yb3 + j,
            yb3 + 4usize + j,
        );
        t0 += p0;
        t1 += p1;
        t2 += p2;
        t3 += p3;
    }
    (
        ys[xb0 / 32usize] * dl * f32::cast_from(t0),
        ys[xb1 / 32usize] * dl * f32::cast_from(t1),
        ys[xb2 / 32usize] * dl * f32::cast_from(t2),
        ys[xb3 / 32usize] * dl * f32::cast_from(t3),
    )
}

/// One 32-element Q4 non-linear chunk: `d` at the block head.
#[cube]
pub fn iq4_nl_chunk(
    w: &[u32],
    base: usize,
    y: &[u32],
    ys: &[f32],
    xbase: usize,
    vals: &[f32],
) -> f32 {
    let d = f16_word_at(w, base);
    let yb = xbase / 4usize;
    let mut acc = 0.0f32;
    for j in 0..4usize {
        let vlo = y[yb + j];
        let vhi = y[yb + 4usize + j];
        #[unroll]
        for e in 0..4usize {
            let b = iq_byte(w, base + 2usize + j * 4usize + e);
            let lo = vals[usize::cast_from(b & 0x0Fu32)];
            let hi = vals[usize::cast_from(b >> 4u32)];
            acc += d * (lo * q8_f32(vlo, e) + hi * q8_f32(vhi, e));
        }
    }
    ys[xbase / 32usize] * acc
}
