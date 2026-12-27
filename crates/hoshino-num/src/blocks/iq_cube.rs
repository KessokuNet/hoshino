//! Device-side IQ decode-and-dot for the fused matvec.
//!
//! Each 256-element IQ block is eight 32-element chunks; a lane owns one
//! chunk and dots it against the Q8 activation vectors. The lookup tables
//! are passed as buffers so the kernels never embed large constants,
//! matching how the Elastic base table reaches its kernel.

use cubecl::prelude::*;

use crate::cube::{f16_word_at, word_at};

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
    y: &[Vector<i32, Const<4>>],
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
            let sgn = f32::reinterpret(0x3F80_0000u32 | (((s >> u32::cast_from(e)) & 1u32) << 31u32));
            acc += f32::cast_from(byte) * sgn * f32::cast_from(v0.extract(e));
        }
        let v1 = y[yb + l * 2usize + 1usize];
        #[unroll]
        for e in 0..4usize {
            let byte = (hi >> u32::cast_from(e * 8usize)) & 0xFFu32;
            let sgn = f32::reinterpret(0x3F80_0000u32 | (((s >> u32::cast_from(e + 4usize)) & 1u32) << 31u32));
            acc += f32::cast_from(byte) * sgn * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq2_xs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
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
            acc += db * f32::cast_from(byte) * sgn * f32::cast_from(v0.extract(e));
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
            acc += db * f32::cast_from(byte) * sgn * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq2_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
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
        let idx = usize::cast_from(
            qb | ((qh << u32::cast_from(8usize - 2usize * l)) & 0x300u32),
        );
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
            acc += db * f32::cast_from(byte) * sgn * f32::cast_from(v0.extract(e));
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
            acc += db * f32::cast_from(byte) * sgn * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq3_xxs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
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
            acc += f32::cast_from(b1) * s1 * f32::cast_from(v0.extract(e))
                + f32::cast_from(b2) * s2 * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq3_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    xbase: usize,
    grid: &[u32],
) -> f32 {
    let d = f16_word_at(w, base);
    let sc = iq_byte(w, base + 106usize + chunk / 2usize);
    let db = if chunk % 2usize == 0usize {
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
        let i1 = usize::cast_from(
            q1 | ((h << u32::cast_from(8usize - 2usize * l)) & 256u32),
        );
        let i2 = usize::cast_from(
            q2 | ((h << u32::cast_from(7usize - 2usize * l)) & 256u32),
        );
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
            acc += f32::cast_from(b1) * s1 * f32::cast_from(v0.extract(e))
                + f32::cast_from(b2) * s2 * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * db * acc
}

#[cube]
pub fn iq1_s_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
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
        let idx = usize::cast_from(
            qb | (((hw >> u32::cast_from(3usize * l)) & 7u32) << 8u32),
        );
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
            acc += dl * (signed + delta) * f32::cast_from(v0.extract(e));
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
            acc += dl * (signed + delta) * f32::cast_from(v1.extract(e));
        }
    }
    ys[xbase / 32usize] * acc
}

#[cube]
pub fn iq4_xs_chunk(
    w: &[u32],
    base: usize,
    chunk: usize,
    y: &[Vector<i32, Const<4>>],
    ys: &[f32],
    xbase: usize,
    vals: &Shared<[f32]>,
) -> f32 {
    let d = f16_word_at(w, base);
    let sc_h = iq_u16(w, base + 2usize);
    let sc_l = iq_byte(w, base + 4usize + chunk / 2usize);
    let lo_nib = sc_l & 0x0Fu32;
    let hi_nib = sc_l >> 4u32;
    let nib = if chunk % 2usize == 0usize { lo_nib } else { hi_nib };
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
            acc += dl
                * (lo * f32::cast_from(vlo.extract(e)) + hi * f32::cast_from(vhi.extract(e)));
        }
    }
    ys[xbase / 32usize] * acc
}

/// One 32-element Q4 non-linear chunk: `d` at the block head.
#[cube]
pub fn iq4_nl_chunk(
    w: &[u32],
    base: usize,
    y: &[Vector<i32, Const<4>>],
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
            acc += d
                * (lo * f32::cast_from(vlo.extract(e)) + hi * f32::cast_from(vhi.extract(e)));
        }
    }
    ys[xbase / 32usize] * acc
}
