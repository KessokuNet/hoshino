//! Register-blocked prefill GEMM for quantized weights.
//!
//! Strata's gfx803 tile, translated: a workgroup owns a `T x T` tile of the
//! output, sixteen by sixteen threads each own a `P x P` block inside it, and
//! the weight tile is dequantized into shared memory once per step so one
//! decode feeds every token in the block. The `P x P` block is what separates
//! this from the fused per-lane decode, where one value read from shared memory
//! feeds a single multiply-add; here it feeds sixteen.
//!
//! Kept separate from [`crate::matmul_lds`] so the two can be timed against
//! each other on the same weights: the decode is shared, only the accumulation
//! shape differs.
use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_num::{q8_f32, word_at};

use crate::matmul_lds::store_row;
use crate::ops::arg;

/// Outputs one thread accumulates: a `P x P` block, so `P = 4` gives sixteen.
const P: usize = 4;
/// Rows and tokens per workgroup tile: sixteen threads of `P` outputs each.
const T: usize = 16 * P;
/// K values staged per step.
const BK: usize = 32;

const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;

pub fn covers(kind: u32, out_dim: usize, in_dim: usize) -> bool {
    matches!(kind, Q8_0 | Q4_K | Q5_K)
        && out_dim > 0
        && out_dim.is_multiple_of(T)
        && in_dim.is_multiple_of(256)
}

#[cube(launch)]
fn tile_gemm_q(
    w: &[u32],
    y: &[u32],
    ys: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
    block_bytes: usize,
    w_base: usize,
    out_base: usize,
    y_base: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let row0 = CUBE_POS_X as usize * T;
    let col0 = CUBE_POS_Y as usize * T;
    if row0 < out_dim && col0 < m {
        let blocks = in_dim / 256usize;
        let steps = in_dim / BK;
        let row_stride = if kind == Q8_0 {
            blocks * 272usize
        } else {
            blocks * block_bytes
        };

        let mut ws_sm = Shared::<[f32]>::new_slice(BK * T);
        let mut as_sm = Shared::<[f32]>::new_slice(BK * T);

        let mut acc = Array::<f32>::new(P * P);
        #[unroll]
        for i in 0..P * P {
            acc[i] = 0.0f32;
        }

        for step in 0..steps {
            let k0 = step * BK;
            // One row and one 16-value half per thread for the first two
            // thread groups, which covers the whole weight tile.
            if tid < 2usize * T {
                let row = tid % T;
                let half = tid / T;
                store_row(
                    &mut ws_sm,
                    w,
                    row,
                    w_base + (row0 + row) * row_stride,
                    step,
                    half,
                    kind,
                    T,
                );
            }
            // Eight activation values per thread over the whole step.
            #[unroll]
            for i in 0..(BK * T) / 256usize {
                let lin = tid + 256usize * i;
                let kk = lin / T;
                let tok = lin % T;
                let t = col0 + tok;
                let mut v = 0.0f32;
                if t < m {
                    let idx = (y_base + t) * in_dim + k0 + kk;
                    let byte = idx % 4usize;
                    v = q8_f32(word_at(y, idx - byte), byte) * ys[idx / 32usize];
                }
                as_sm[kk * T + tok] = v;
            }
            sync_cube();

            #[unroll]
            for kk in 0..BK {
                let mut av = Array::<f32>::new(P);
                let mut bv = Array::<f32>::new(P);
                #[unroll]
                for i in 0..P {
                    av[i] = ws_sm[kk * T + tx * P + i];
                    bv[i] = as_sm[kk * T + ty * P + i];
                }
                #[unroll]
                for i in 0..P {
                    #[unroll]
                    for j in 0..P {
                        acc[i * P + j] = fma(av[i], bv[j], acc[i * P + j]);
                    }
                }
            }
            sync_cube();
        }

        #[unroll]
        for j in 0..P {
            let t = col0 + ty * P + j;
            if t < m {
                #[unroll]
                for i in 0..P {
                    let row = row0 + tx * P + i;
                    if row < out_dim {
                        out[(out_base + t) * out_dim + row] = acc[i * P + j];
                    }
                }
            }
        }
    }
}

pub fn launch(
    client: &Client,
    w: &Handle,
    w_words: usize,
    y: &Handle,
    y_len: usize,
    ys: &Handle,
    ys_len: usize,
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    m: usize,
    kind: u32,
    w_base: usize,
    out_base: usize,
    y_base: usize,
) {
    assert!(
        covers(kind, out_dim, in_dim),
        "tile gemm shape out={out_dim} in={in_dim} kind={kind}"
    );
    let block_bytes = match kind {
        Q8_0 => 34usize,
        Q4_K => 144usize,
        _ => 176usize,
    };
    tile_gemm_q::launch(
        client,
        CubeCount::Static(out_dim.div_ceil(T) as u32, m.div_ceil(T) as u32, 1),
        CubeDim::new_2d(16u32, 16u32),
        arg(w, w_words),
        arg(y, y_len),
        arg(ys, ys_len),
        arg(out, out_dim * m),
        out_dim,
        in_dim,
        m,
        kind,
        block_bytes,
        w_base,
        out_base,
        y_base,
    );
}
