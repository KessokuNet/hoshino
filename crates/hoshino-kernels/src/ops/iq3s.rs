//! IQ3_S expert GEMM in int8 arithmetic.
//!
//! The blocks are decoded once and reused across a chunk of tokens, which is
//! what a one-token-per-workgroup kernel cannot do: IQ3_S decode is ~20 scalar
//! ops per 32 weights, so without that reuse the decode dominates.
//!
//! Two arithmetic paths share that schedule. gfx803 has no dp4a but
//! `v_mad_i32_i24` runs at full rate, and one 24-bit operand carries two int8
//! weights, so [`iq3s_expert_mm_mad24`] halves the multiplies (worth ~2x) at the
//! price of the code bias and accumulator bias those packed fields need. Every
//! other backend just gets [`iq3s_expert_mm`], which does the multiplies
//! directly; it must stay free of `gcn` because wgpu is the primary target.
use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

#[cfg(feature = "rocm")]
use crate::gcn;
use crate::ops::arg;

const BLOCK_BYTES: usize = 110;
const QK_K: usize = 256;
/// Tokens one lane amortizes its weight decode over.
const TOK: usize = 8;
/// Row pairs per workgroup: one lane each, so 32 pairs share a workgroup slot.
const LANES: usize = 32;

/// Which arithmetic primitive the launch uses.
#[derive(Clone, Copy)]
pub enum Path {
    /// Plain int32 multiplies; runs on any cubecl backend.
    Portable,
    /// Packed 24-bit multiplies via `v_mad_i32_i24`; needs the `rocm` feature.
    Packed,
}

#[cube]
fn byte_at(w: &[u32], at: usize) -> u32 {
    let sh = u32::cast_from((at % 4usize) * 8usize);
    (w[at / 4usize] >> sh) & 0xFFu32
}

/// One int8 lane of an activation word, sign extended.
#[cube]
fn int8_at(word: u32, shift: u32) -> i32 {
    let v = i32::cast_from((word >> shift) & 0xFFu32);
    if v > 127i32 { v - 256i32 } else { v }
}

/// `v` negated when `neg` is set.
#[cube]
fn signed(v: i32, neg: i32) -> i32 {
    if neg == 1i32 { 0i32 - v } else { v }
}

/// Byte offsets of sub-block `s` inside one IQ3_S block — its 32 code bytes, its
/// four sign bytes — plus its high-bit byte.
#[cube]
fn sub_block(w: &[u32], b: usize, s: usize) -> (usize, usize, u32) {
    (
        b + 2usize + (s / 2usize) * 16usize + (s % 2usize) * 8usize,
        b + 74usize + (s / 2usize) * 8usize + (s % 2usize) * 4usize,
        byte_at(w, b + 66usize + s),
    )
}

/// A sub-block's dequant factor: the block scale times `1 + 2n` from its step
/// nibble.
#[cube]
fn sub_block_scale(w: &[u32], b: usize, s: usize) -> f32 {
    let d = hoshino_num::f16_word_at(w, b);
    let step = byte_at(w, b + 106usize + s / 2usize);
    let n = if s.is_multiple_of(2usize) {
        step & 0xFu32
    } else {
        (step >> 4u32) & 0xFu32
    };
    d * (1.0f32 + 2.0f32 * f32::cast_from(n))
}

/// The four grid words and the two sign bytes weight byte pair `l` of a row pair
/// reads: row 0's two halves first, then row 1's.
///
/// Both kernels decode through here, so the block layout lives in one place and
/// the loads stay hoisted out of the per-code loop.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pair_at(
    w: &[u32],
    grid: &[u32],
    qs0: usize,
    qs1: usize,
    sg0: usize,
    sg1: usize,
    qh0: u32,
    qh1: u32,
    l: usize,
) -> (u32, u32, u32, u32, u32, u32) {
    let sh1 = u32::cast_from(8usize - 2usize * l);
    let sh2 = u32::cast_from(7usize - 2usize * l);
    let i1_0 = byte_at(w, qs0 + 2usize * l) | ((qh0 << sh1) & 256u32);
    let i2_0 = byte_at(w, qs0 + 2usize * l + 1usize) | ((qh0 << sh2) & 256u32);
    let i1_1 = byte_at(w, qs1 + 2usize * l) | ((qh1 << sh1) & 256u32);
    let i2_1 = byte_at(w, qs1 + 2usize * l + 1usize) | ((qh1 << sh2) & 256u32);
    (
        grid[i1_0 as usize],
        grid[i2_0 as usize],
        grid[i1_1 as usize],
        grid[i2_1 as usize],
        byte_at(w, sg0 + l),
        byte_at(w, sg1 + l),
    )
}

/// The four int8 codes at sign half `j` of a decoded pair, in [`pair_at`]'s
/// order.
#[cube]
fn codes_at(
    g10: u32,
    g20: u32,
    g11: u32,
    g21: u32,
    m0: u32,
    m1: u32,
    j: usize,
) -> (i32, i32, i32, i32) {
    let bit = u32::cast_from(j);
    let bit4 = u32::cast_from(4usize + j);
    let n0 = i32::cast_from((m0 >> bit) & 1u32);
    let n1 = i32::cast_from((m1 >> bit) & 1u32);
    let n0b = i32::cast_from((m0 >> bit4) & 1u32);
    let n1b = i32::cast_from((m1 >> bit4) & 1u32);
    let sh = u32::cast_from(8usize * j);
    let a0 = i32::cast_from((g10 >> sh) & 0xFFu32);
    let b0 = i32::cast_from((g20 >> sh) & 0xFFu32);
    let a1 = i32::cast_from((g11 >> sh) & 0xFFu32);
    let b1 = i32::cast_from((g21 >> sh) & 0xFFu32);
    (
        signed(a0, n0),
        signed(b0, n0b),
        signed(a1, n1),
        signed(b1, n1b),
    )
}

/// One expert's gate or up projection: `out_dim` rows of `in_dim` IQ3_S
/// weights against `n_tokens` int8 activations, two rows per lane, `TOK` tokens
/// per workgroup slot.
///
/// `w_off` is the expert's byte offset inside the staged slab, `x_off` its
/// byte offset in the activation tensor, and `xs_off`/`out_off` the element
/// offsets of its scales and output rows, so a routed batch can share one
/// staged tensor per projection.
#[cube(launch)]
pub fn iq3s_expert_mm(
    w: &[u32],
    grid: &[u32],
    x: &[u32],
    xs: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_tokens: usize,
    w_off: usize,
    x_off: usize,
    xs_off: usize,
    out_off: usize,
) {
    let p = CUBE_POS_X as usize * LANES + UNIT_POS_X as usize;
    let t0 = CUBE_POS_Y as usize * TOK;
    if t0 < n_tokens && p * 2usize < out_dim {
        let nb = in_dim / QK_K;
        let row_bytes = BLOCK_BYTES * nb;
        let base0 = w_off + 2usize * p * row_bytes;
        let base1 = base0 + row_bytes;

        let mut lo = Array::<f32>::new(TOK);
        let mut hi = Array::<f32>::new(TOK);
        for i in 0..TOK {
            lo[i] = 0.0f32;
            hi[i] = 0.0f32;
        }

        for b in 0..nb {
            let b0 = base0 + b * BLOCK_BYTES;
            let b1 = base1 + b * BLOCK_BYTES;

            for s in 0..8usize {
                let dw0 = sub_block_scale(w, b0, s);
                let dw1 = sub_block_scale(w, b1, s);
                let (qs0, sg0, qh0) = sub_block(w, b0, s);
                let (qs1, sg1, qh1) = sub_block(w, b1, s);

                for l in 0..4usize {
                    let (g10, g20, g11, g21, m0, m1) =
                        pair_at(w, grid, qs0, qs1, sg0, sg1, qh0, qh1, l);
                    let iw0 = x_off / 4usize + (b * QK_K + s * 32usize) / 4usize + 2usize * l;
                    let xb0 = xs_off + b * 8usize + s;

                    for j in 0..4usize {
                        let (c0_a, c0_b, c1_a, c1_b) = codes_at(g10, g20, g11, g21, m0, m1, j);
                        let sh = u32::cast_from((j % 4usize) * 8usize);

                        for i in 0..TOK {
                            let t = t0 + i;
                            if t < n_tokens {
                                let xa = int8_at(x[iw0 + t * in_dim / 4usize], sh);
                                let xb = int8_at(x[iw0 + t * in_dim / 4usize + 1usize], sh);
                                let xd = xs[xb0 + t * (in_dim / 32usize)];
                                let s0 = c0_a * xa + c0_b * xb;
                                let s1 = c1_a * xa + c1_b * xb;
                                lo[i] += f32::cast_from(s0) * dw0 * xd;
                                hi[i] += f32::cast_from(s1) * dw1 * xd;
                            }
                        }
                    }
                }
            }
        }

        for i in 0..TOK {
            let t = t0 + i;
            if t < n_tokens {
                out[out_off + t * out_dim + 2usize * p] = lo[i];
                out[out_off + t * out_dim + 2usize * p + 1usize] = hi[i];
            }
        }
    }
}

/// [`iq3s_expert_mm`] with two int8 weights packed into one `v_mad_i32_i24`.
///
/// Both codes are biased by 16 so no negative byte sign-extends out of its
/// 16-bit field, and the accumulator starts at `0x8000` so two terms stay
/// positive; the biases leave at the flush.
#[cfg(feature = "rocm")]
#[cube(launch)]
pub fn iq3s_expert_mm_mad24(
    w: &[u32],
    grid: &[u32],
    x: &[u32],
    xs: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_tokens: usize,
    w_off: usize,
    x_off: usize,
    xs_off: usize,
    out_off: usize,
) {
    let p = CUBE_POS_X as usize * LANES + UNIT_POS_X as usize;
    let t0 = CUBE_POS_Y as usize * TOK;
    if t0 < n_tokens && p * 2usize < out_dim {
        let nb = in_dim / QK_K;
        let row_bytes = BLOCK_BYTES * nb;
        let base0 = w_off + 2usize * p * row_bytes;
        let base1 = base0 + row_bytes;

        let mut lo = Array::<f32>::new(TOK);
        let mut hi = Array::<f32>::new(TOK);
        for i in 0..TOK {
            lo[i] = 0.0f32;
            hi[i] = 0.0f32;
        }

        for b in 0..nb {
            let b0 = base0 + b * BLOCK_BYTES;
            let b1 = base1 + b * BLOCK_BYTES;

            for s in 0..8usize {
                let dw0 = sub_block_scale(w, b0, s);
                let dw1 = sub_block_scale(w, b1, s);
                let (qs0, sg0, qh0) = sub_block(w, b0, s);
                let (qs1, sg1, qh1) = sub_block(w, b1, s);

                for l in 0..4usize {
                    let (g10, g20, g11, g21, m0, m1) =
                        pair_at(w, grid, qs0, qs1, sg0, sg1, qh0, qh1, l);
                    let iw0 = x_off / 4usize + (b * QK_K + s * 32usize) / 4usize + 2usize * l;
                    let xb0 = xs_off + b * 8usize + s;

                    for j in 0..4usize {
                        let (c0_a, c0_b, c1_a, c1_b) = codes_at(g10, g20, g11, g21, m0, m1, j);
                        let wp_a = (c0_a + 16i32) | ((c1_a + 16i32) << 16i32);
                        let wp_b = (c0_b + 16i32) | ((c1_b + 16i32) << 16i32);
                        let sh = i32::cast_from((j % 4usize) * 8usize);

                        for i in 0..TOK {
                            let t = t0 + i;
                            if t < n_tokens {
                                let xa =
                                    gcn::bfe_i32(x[iw0 + t * in_dim / 4usize] as i32, sh, 8i32);
                                let xb = gcn::bfe_i32(
                                    x[iw0 + t * in_dim / 4usize + 1usize] as i32,
                                    sh,
                                    8i32,
                                );
                                let xd = xs[xb0 + t * (in_dim / 32usize)];
                                let acc = gcn::mad24(wp_a, xa, 0x8000i32);
                                let acc = gcn::mad24(wp_b, xb, acc);
                                let sxa = xa + xb;
                                let s0 = (acc & 0xFFFFi32) - 0x8000i32 - 16i32 * sxa;
                                let s1 = gcn::bfe_i32(acc, 16i32, 16i32) - 16i32 * sxa;
                                lo[i] += f32::cast_from(s0) * dw0 * xd;
                                hi[i] += f32::cast_from(s1) * dw1 * xd;
                            }
                        }
                    }
                }
            }
        }

        for i in 0..TOK {
            let t = t0 + i;
            if t < n_tokens {
                out[out_off + t * out_dim + 2usize * p] = lo[i];
                out[out_off + t * out_dim + 2usize * p + 1usize] = hi[i];
            }
        }
    }
}

/// Launches the expert GEMM for one expert's slice of the staged batch.
///
/// `path` asks for the packed arithmetic; without the `rocm` feature only the
/// portable kernel exists, so the request degrades to it.
#[allow(clippy::too_many_arguments)]
pub fn launch(
    client: &Client,
    w: &Handle,
    w_words: usize,
    x: &Handle,
    x_len: usize,
    xs: &Handle,
    xs_len: usize,
    out: &Handle,
    out_len: usize,
    out_dim: usize,
    in_dim: usize,
    n_tokens: usize,
    w_off: usize,
    x_off: usize,
    xs_off: usize,
    out_off: usize,
    path: Path,
) {
    // The 3-bit grid is a 512-entry constant table, so it is uploaded per launch
    // instead of being threaded through every caller.
    let mut bytes = Vec::with_capacity(hoshino_num::blocks::iq::iq3s_grid.len() * 4usize);
    for v in hoshino_num::blocks::iq::iq3s_grid.iter() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let grid = client.create_from_slice(&bytes);
    let count = CubeCount::Static(
        out_dim.div_ceil(2).div_ceil(LANES) as u32,
        n_tokens.div_ceil(TOK) as u32,
        1,
    );
    let dim = CubeDim::new_1d(LANES as u32);

    macro_rules! fire {
        ($kernel:ident) => {
            $kernel::launch(
                client,
                count,
                dim,
                arg(w, w_words),
                arg(&grid, hoshino_num::blocks::iq::iq3s_grid.len()),
                arg(x, x_len),
                arg(xs, xs_len),
                arg(out, out_len),
                out_dim,
                in_dim,
                n_tokens,
                w_off,
                x_off,
                xs_off,
                out_off,
            )
        };
    }

    #[cfg(feature = "rocm")]
    if matches!(path, Path::Packed) {
        fire!(iq3s_expert_mm_mad24);
        return;
    }

    #[cfg(not(feature = "rocm"))]
    let _ = path;

    fire!(iq3s_expert_mm);
}
