//! Q8_1 activation packing and the K-quant matvec kernels.
//!
//! Weights stay packed in VRAM. Activations are packed as Q8_1: 32 signed bytes
//! in 8 words plus one f32 scale per block. Each 64-lane plane handles one
//! output row (two rows per lane, so an activation read feeds both), four
//! planes per workgroup. Dots use `dp4a`, which the Vulkan backend lowers to
//! the device's packed integer dot product where available.
//!
//! Where it is not available the backend substitutes `cubecl`'s
//! `dp4a_polyfill`, which sign-extends both operands out of the packed bytes
//! and then multiplies. That is only competitive when the weights really are
//! packed as bytes; feeding it codes that a block format already produced as
//! `i32` pays for packing and unpacking the same value twice, so decode those
//! inline against the activation bytes instead (see `dot4_word`).

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use hoshino_num::QuantFormat;
use hoshino_num::blocks::{
    Q4_K_BLOCK_WORDS, Q5_K_BLOCK_WORDS, Q6_K_BLOCK_BYTES, dot_q4k_chunk, dot_q4k_chunk_f32,
    dot_q5k_chunk, dot_q5k_chunk_f32, dot_q6k_chunk, dot_q6k_chunk_f32,
};

use super::{ROWS_PER_GROUP, ROWS_PER_LANE, arg, clamp_row, grid};

const QK_K: usize = 256;

/// Pack `n` floats into Q8_1 blocks: eight `u32` words of signed bytes and one
/// f32 scale per 32-element block.
#[cube(launch)]
fn quantize_q8_kernel(x: &[f32], y: &mut [u32], ys: &mut [f32], n: usize) {
    let b = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if b < n / 32usize {
        let base = b * 32usize;
        let mut amax = 0.0f32;
        #[unroll]
        for i in 0..32usize {
            let v = f32::abs(x[base + i]);
            if v > amax {
                amax = v;
            }
        }
        let d = amax / 127.0f32;
        let inv = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
        #[unroll]
        for k in 0..8usize {
            let mut word = 0u32;
            #[unroll]
            for j in 0..4usize {
                let v = x[base + k * 4usize + j] * inv;
                let r = if v >= 0.0f32 { v + 0.5f32 } else { v - 0.5f32 };
                let qi = i32::cast_from(r);
                let byte = u32::cast_from(qi) & 0xFFu32;
                word = word | (byte << u32::cast_from(j * 8usize));
            }
            y[base / 4usize + k] = word;
        }
        ys[b] = d;
    }
}

/// Inverse of [`quantize_q8`] for the rounded values.
#[cube(launch)]
fn dequant_q8_kernel(y: &[u32], ys: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let word = y[i / 4usize];
        let sh = u32::cast_from((i % 4usize) * 8usize);
        let byte = (word >> sh) & 0xFFu32;
        let q = if byte >= 128u32 {
            f32::cast_from(byte) - 256.0f32
        } else {
            f32::cast_from(byte)
        };
        out[i] = q * ys[i / 32usize];
    }
}

#[cube(launch)]
fn matvec_q4k(w: &[u32], y: &[u32], ys: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q4_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q4_K_BLOCK_WORDS;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let yb = c * 2usize;
            acc0 += dot_q4k_chunk(w, base0 + b * Q4_K_BLOCK_WORDS, g, y, ys, yb);
            acc1 += dot_q4k_chunk(w, base1 + b * Q4_K_BLOCK_WORDS, g, y, ys, yb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

#[cube(launch)]
fn matvec_q5k(w: &[u32], y: &[u32], ys: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q5_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q5_K_BLOCK_WORDS;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let yb = c * 2usize;
            acc0 += dot_q5k_chunk(w, base0 + b * Q5_K_BLOCK_WORDS, g, y, ys, yb);
            acc1 += dot_q5k_chunk(w, base1 + b * Q5_K_BLOCK_WORDS, g, y, ys, yb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

#[cube(launch)]
fn matvec_q6k(w: &[u32], y: &[u32], ys: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q6_K_BLOCK_BYTES;
        let base1 = row2 * nb * Q6_K_BLOCK_BYTES;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let yb = c * 2usize;
            acc0 += dot_q6k_chunk(w, base0 + b * Q6_K_BLOCK_BYTES, g, y, ys, yb);
            acc1 += dot_q6k_chunk(w, base1 + b * Q6_K_BLOCK_BYTES, g, y, ys, yb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

/// K-quant matvec straight off f32 activations, so no `quantize_q8` pass and no
/// per-block activation scale (kernels from `kq_fma` in infr).
#[cube(launch)]
fn matvec_q4k_f32(w: &[u32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q4_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q4_K_BLOCK_WORDS;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let xb = b * QK_K + g * 64usize;
            acc0 += dot_q4k_chunk_f32(w, base0 + b * Q4_K_BLOCK_WORDS, g, x, xb);
            acc1 += dot_q4k_chunk_f32(w, base1 + b * Q4_K_BLOCK_WORDS, g, x, xb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

/// [`matvec_q4k_f32`] for Q5_K.
#[cube(launch)]
fn matvec_q5k_f32(w: &[u32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q5_K_BLOCK_WORDS;
        let base1 = row2 * nb * Q5_K_BLOCK_WORDS;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let xb = b * QK_K + g * 64usize;
            acc0 += dot_q5k_chunk_f32(w, base0 + b * Q5_K_BLOCK_WORDS, g, x, xb);
            acc1 += dot_q5k_chunk_f32(w, base1 + b * Q5_K_BLOCK_WORDS, g, x, xb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

/// [`matvec_q4k_f32`] for Q6_K.
#[cube(launch)]
fn matvec_q6k_f32(w: &[u32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    let tid = UNIT_POS_X as usize;
    let lane = tid % 64usize;
    let plane = tid / 64usize;
    let group = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = (group * ROWS_PER_GROUP + plane) * ROWS_PER_LANE;
    if row < out_dim {
        let row2 = clamp_row(row + 1usize, out_dim);
        let nb = in_dim / QK_K;
        let nchunks = nb * 4usize;
        let base0 = row * nb * Q6_K_BLOCK_BYTES;
        let base1 = row2 * nb * Q6_K_BLOCK_BYTES;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut c = lane;
        while c < nchunks {
            let b = c / 4usize;
            let g = c % 4usize;
            let xb = b * QK_K + g * 64usize;
            acc0 += dot_q6k_chunk_f32(w, base0 + b * Q6_K_BLOCK_BYTES, g, x, xb);
            acc1 += dot_q6k_chunk_f32(w, base1 + b * Q6_K_BLOCK_BYTES, g, x, xb);
            c += 64usize;
        }
        let s0 = plane_sum(acc0);
        let s1 = plane_sum(acc1);
        if lane == 0usize {
            out[row] = s0;
            if row + 1usize < out_dim {
                out[row2] = s1;
            }
        }
    }
}

/// Launch the f32-activation K-quant matvec for `fmt`, returning false for any
/// other format.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_matvec_f32_act(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    x: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
) -> bool {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535).max(1);
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    let words = out_dim * fmt.row_words(in_dim);
    match fmt {
        QuantFormat::Q4_K => matvec_q4k_f32::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(x, in_dim),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q5_K => matvec_q5k_f32::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(x, in_dim),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q6_K => matvec_q6k_f32::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(x, in_dim),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        _ => return false,
    }
    true
}

/// Launch the K-quant matvec for `fmt`, returning false for other formats.
pub(super) fn launch_matvec_quant(
    client: &Client,
    fmt: QuantFormat,
    w: &Handle,
    y: &Handle,
    ys: &Handle,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
) -> bool {
    let groups = out_dim.div_ceil(ROWS_PER_GROUP * ROWS_PER_LANE);
    let gx = groups.min(65535).max(1);
    let count = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
    let dim = CubeDim::new_1d(64 * ROWS_PER_GROUP as u32);
    let words = out_dim * fmt.row_words(in_dim);
    match fmt {
        QuantFormat::Q4_K => matvec_q4k::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim / 4),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q5_K => matvec_q5k::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim / 4),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        QuantFormat::Q6_K => matvec_q6k::launch(
            client,
            count,
            dim,
            arg(w, words),
            arg(y, in_dim / 4),
            arg(ys, in_dim / 32),
            arg(out, out_dim),
            out_dim,
            in_dim,
        ),
        _ => return false,
    }
    true
}

impl super::Ops {
    /// Q8-quantize `n` activation values (a multiple of 32) into packed words
    /// `y` and one f32 scale per 32-element block in `ys`.
    pub fn quantize_q8(client: &Client, x: &Handle, y: &Handle, ys: &Handle, n: usize) {
        let (count, block) = grid(n / 32);
        quantize_q8_kernel::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(y, n / 4),
            arg(ys, n / 32),
            n,
        );
    }

    /// Write the f32 values [`Self::quantize_q8`] rounded to.
    pub fn dequant_q8(client: &Client, y: &Handle, ys: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);
        dequant_q8_kernel::launch(
            client,
            count,
            block,
            arg(y, n / 4),
            arg(ys, n / 32),
            arg(out, n),
            n,
        );
    }
}
