//! RMS, L2, and hyper-connection normalizations.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use super::{arg, grid};

#[cube(launch)]
fn rms_norm_heads(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    eps: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * in_stride;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            out[h * dim + i] = x[base + i] * inv * w[i];
            i += 64usize;
        }
    }
}

#[cube(launch)]
fn rms_norm_heads_batch(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    dim: usize,
    in_stride: usize,
    row_stride: usize,
    eps: f32,
) {
    let h_all = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h_all < count * n_heads {
        let tok = h_all / n_heads;
        let h = h_all % n_heads;
        let base = tok * row_stride + h * in_stride;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            out[h_all * dim + i] = x[base + i] * inv * w[i];
            i += 64usize;
        }
    }
}

#[cube(launch)]
fn l2norm_heads(x: &[f32], out: &mut [f32], n_heads: usize, dim: usize, eps: f32, scale: f32) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = scale / f32::sqrt(sum + eps);
        let mut i = lane;
        while i < dim {
            out[base + i] = x[base + i] * inv;
            i += 64usize;
        }
    }
}

#[cube(launch)]
fn hc_rms_norm(x: &[f32], norm: &[f32], out: &mut [f32], hc: usize, ne: usize, eps: f32) {
    let s = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if s < hc {
        let base = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
            i += 64usize;
        }
    }
}

#[cube]
fn pack_q8_blocks(
    out: &mut [f32],
    y: &mut [u32],
    ys: &mut [f32],
    base: usize,
    ne: usize,
    lane: usize,
) {
    let blocks = ne / 32usize;
    let mut blk = lane;
    while blk < blocks {
        let b0 = base + blk * 32usize;
        let mut amax = 0.0f32;
        for j in 0..32usize {
            let a = f32::abs(out[b0 + j]);
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0f32;
        let invd = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };
        let qbase = b0 / 4usize;
        for k in 0..8usize {
            let mut word = 0u32;
            for j in 0..4usize {
                let v = out[b0 + k * 4usize + j] * invd;
                let r = if v >= 0.0f32 { v + 0.5f32 } else { v - 0.5f32 };
                let byte = u32::cast_from(i32::cast_from(r)) & 0xFFu32;
                word = word | (byte << u32::cast_from(j * 8usize));
            }
            y[qbase + k] = word;
        }
        ys[base / 32usize + blk] = d;
        blk += 64usize;
    }
}

#[cube(launch)]
fn hc_rms_norm_q8(
    x: &[f32],
    norm: &[f32],
    out: &mut [f32],
    y: &mut [u32],
    ys: &mut [f32],
    hc: usize,
    ne: usize,
    eps: f32,
) {
    let s = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if s < hc {
        let base = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
            i += 64usize;
        }
        sync_cube();
        pack_q8_blocks(out, y, ys, base, ne, lane);
    }
}

#[cube(launch)]
fn hc_rms_norm_q8_batch(
    x: &[f32],
    norm: &[f32],
    out: &mut [f32],
    y: &mut [u32],
    ys: &mut [f32],
    count: usize,
    hc: usize,
    ne: usize,
    eps: f32,
) {
    let idx = CUBE_POS_X as usize;
    let tok = idx / hc;
    let s = idx % hc;
    let lane = UNIT_POS_X as usize;
    if tok < count {
        let base = tok * hc * ne + s * ne;
        let nbase = s * ne;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < ne {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(ne) + eps);
        let mut i = lane;
        while i < ne {
            out[base + i] = x[base + i] * inv * norm[nbase + i];
            i += 64usize;
        }
        sync_cube();
        pack_q8_blocks(out, y, ys, base, ne, lane);
    }
}

#[cube(launch)]
fn hc_lo_act(buf: &mut [f32], scale: f32, n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let v = buf[i] * scale;
        buf[i] = v / (1.0f32 + f32::exp(-v));
    }
}

#[cube(launch)]
fn hc_gate_sum(xn: &[f32], gate: &[f32], out: &mut [f32], hc: usize, ne: usize, scale: f32) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < ne {
        let mut acc = 0.0f32;
        for s in 0..hc {
            let p = s * ne + i;
            let g = gate[p];
            acc += xn[p] / (1.0f32 + f32::exp(-g));
        }
        out[i] = acc * scale;
    }
}

#[cube(launch)]
fn hc_gate_sum_batch(
    xn: &[f32],
    gate: &[f32],
    out: &mut [f32],
    count: usize,
    hc: usize,
    ne: usize,
    scale: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < count * ne {
        let tok = i / ne;
        let j = i % ne;
        let base = tok * hc * ne + j;
        let mut acc = 0.0f32;
        for s in 0..hc {
            let p = base + s * ne;
            let g = gate[p];
            acc += xn[p] / (1.0f32 + f32::exp(-g));
        }
        out[i] = acc * scale;
    }
}

#[cube(launch)]
fn hc_combine(res: &mut [f32], sub: &[f32], inject: &[f32], hc: usize, ne: usize, inv_hc: f32) {
    let idx = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if idx < hc * ne {
        let s = idx / ne;
        let i = idx % ne;
        let g = inject[s] * inv_hc;
        res[idx] += sub[i] * 2.0f32 / (1.0f32 + f32::exp(-g));
    }
}

#[cube(launch)]
fn hc_combine_batch(
    res: &mut [f32],
    sub: &[f32],
    inject: &[f32],
    count: usize,
    hc: usize,
    ne: usize,
    inv_hc: f32,
) {
    let idx = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if idx < count * hc * ne {
        let tok = idx / (hc * ne);
        let rem = idx % (hc * ne);
        let s = rem / ne;
        let i = rem % ne;
        let g = inject[tok * hc + s] * inv_hc;
        res[idx] += sub[tok * ne + i] * 2.0f32 / (1.0f32 + f32::exp(-g));
    }
}

impl super::Ops {
    pub fn rms_norm_heads(
        client: &Client,
        x: &Handle,
        w: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        eps: f32,
    ) {
        rms_norm_heads::launch(
            client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, n_heads * in_stride),
            arg(w, dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            in_stride,
            eps,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_heads_batch(
        client: &Client,
        x: &Handle,
        w: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        dim: usize,
        in_stride: usize,
        row_stride: usize,
        eps: f32,
    ) {
        rms_norm_heads_batch::launch(
            client,
            CubeCount::Static((count * n_heads) as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, count * row_stride),
            arg(w, dim),
            arg(out, count * n_heads * dim),
            count,
            n_heads,
            dim,
            in_stride,
            row_stride,
            eps,
        );
    }

    pub fn l2norm_heads(
        client: &Client,
        x: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        eps: f32,
        scale: f32,
    ) {
        l2norm_heads::launch(
            client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, n_heads * dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            eps,
            scale,
        );
    }

    pub fn hc_rms_norm(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        hc_rms_norm::launch(
            client,
            CubeCount::Static(hc as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, hc * ne),
            arg(norm, hc * ne),
            arg(out, hc * ne),
            hc,
            ne,
            eps,
        );
    }

    pub fn hc_rms_norm_q8(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        y: &Handle,
        ys: &Handle,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        hc_rms_norm_q8::launch(
            client,
            CubeCount::Static(hc as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, hc * ne),
            arg(norm, hc * ne),
            arg(out, hc * ne),
            arg(y, hc * ne / 4),
            arg(ys, hc * ne / 32),
            hc,
            ne,
            eps,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_rms_norm_q8_batch(
        client: &Client,
        x: &Handle,
        norm: &Handle,
        out: &Handle,
        y: &Handle,
        ys: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        eps: f32,
    ) {
        let n = count * hc * ne;
        hc_rms_norm_q8_batch::launch(
            client,
            CubeCount::Static((count * hc) as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(x, n),
            arg(norm, hc * ne),
            arg(out, n),
            arg(y, n / 4),
            arg(ys, n / 32),
            count,
            hc,
            ne,
            eps,
        );
    }

    pub fn hc_lo_act(client: &Client, buf: &Handle, scale: f32, n: usize) {
        let (count, block) = grid(n);
        hc_lo_act::launch(client, count, block, arg(buf, n), scale, n);
    }

    pub fn hc_gate_sum(
        client: &Client,
        xn: &Handle,
        gate: &Handle,
        out: &Handle,
        hc: usize,
        ne: usize,
        scale: f32,
    ) {
        let (count, block) = grid(ne);
        hc_gate_sum::launch(
            client,
            count,
            block,
            arg(xn, hc * ne),
            arg(gate, hc * ne),
            arg(out, ne),
            hc,
            ne,
            scale,
        );
    }

    pub fn hc_gate_sum_batch(
        client: &Client,
        xn: &Handle,
        gate: &Handle,
        out: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        scale: f32,
    ) {
        let (grid_count, block) = grid(count * ne);
        hc_gate_sum_batch::launch(
            client,
            grid_count,
            block,
            arg(xn, count * hc * ne),
            arg(gate, count * hc * ne),
            arg(out, count * ne),
            count,
            hc,
            ne,
            scale,
        );
    }

    pub fn hc_combine(
        client: &Client,
        res: &Handle,
        sub: &Handle,
        inject: &Handle,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) {
        let (count, block) = grid(hc * ne);
        hc_combine::launch(
            client,
            count,
            block,
            arg(res, hc * ne),
            arg(sub, ne),
            arg(inject, hc),
            hc,
            ne,
            inv_hc,
        );
    }

    pub fn hc_combine_batch(
        client: &Client,
        res: &Handle,
        sub: &Handle,
        inject: &Handle,
        count: usize,
        hc: usize,
        ne: usize,
        inv_hc: f32,
    ) {
        let (grid_count, block) = grid(count * hc * ne);
        hc_combine_batch::launch(
            client,
            grid_count,
            block,
            arg(res, count * hc * ne),
            arg(sub, count * ne),
            arg(inject, count * hc),
            count,
            hc,
            ne,
            inv_hc,
        );
    }
}
