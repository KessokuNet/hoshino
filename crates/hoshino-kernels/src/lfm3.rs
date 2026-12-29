//! LFM3 pieces that are not a matvec: the gated short convolution, interleaved
//! RoPE with per-pair divisors, and the per-head sigmoid on the attention output.
//!
//! The convolution matches llama.cpp's `build_lfm_shortconv`: one token of
//! `B | C | X`, `out = C ⊙ conv(B ⊙ X)`, kernel tap 0 the oldest. RoPE is
//! llama.cpp's NORM pairing (elements `2p`, `2p+1`), which is what an LFM3 GGUF
//! is converted for — not the rotate-half pairing in the Hugging Face module.
//! A divisor of `1e30` (the tail of `rope_freqs.weight`) shrinks that pair's
//! angle to zero, so the pair is left where it is.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use crate::ops::arg;

fn grid(n: usize) -> (CubeCount, CubeDim) {
    // Dispatch dimensions cap at 65535 workgroups, so spill blocks onto y.
    let blocks = n.div_ceil(256).max(1);
    let gx = blocks.min(65535);
    (
        CubeCount::Static(gx as u32, blocks.div_ceil(gx) as u32, 1),
        CubeDim::new_1d(256),
    )
}

/// One token of the gated short convolution. `state` holds the previous `kk - 1`
/// rows of `B ⊙ X`, oldest first, and is rotated to drop the oldest.
#[cube(launch)]
pub fn short_conv(
    bcx: &[f32],
    state: &mut [f32],
    conv: &[f32],
    out: &mut [f32],
    channels: usize,
    kk: usize,
) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c < channels {
        let bx = bcx[c] * bcx[2usize * channels + c];
        let km1 = kk - 1usize;
        let mut acc = 0.0f32;
        let mut j = 0usize;
        while j < km1 {
            acc += state[j * channels + c] * conv[c * kk + j];
            j += 1usize;
        }
        acc += bx * conv[c * kk + km1];
        out[c] = bcx[channels + c] * acc;
        let mut s = 0usize;
        while s + 1usize < km1 {
            state[s * channels + c] = state[(s + 1usize) * channels + c];
            s += 1usize;
        }
        if km1 > 0usize {
            state[(km1 - 1usize) * channels + c] = bx;
        }
    }
}

/// Interleaved RoPE. Pair `p` is elements `2p` and `2p + 1`, turned by
/// `pos * theta^(-2p/rope_dim) / freq[p]`. Pairs past `rope_dim` are not touched.
#[cube(launch)]
pub fn rope_norm(
    x: &mut [f32],
    freq: &[f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    let pairs = rope_dim / 2usize;
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_heads * pairs {
        let h = i / pairs;
        let p = i % pairs;
        let angle = f32::cast_from(pos)
            / (f32::powf(theta, 2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim)) * freq[p]);
        let c = f32::cos(angle);
        let s = f32::sin(angle);
        let base = h * head_dim + 2usize * p;
        let x0 = x[base];
        let x1 = x[base + 1usize];
        x[base] = x0 * c - x1 * s;
        x[base + 1usize] = x0 * s + x1 * c;
    }
}

/// `out[h, :] = attn[h, :] * sigmoid(logit[h])`. One logit per head, broadcast
/// across the head.
#[cube(launch)]
pub fn head_gate(attn: &[f32], logit: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let total = n_heads * head_dim;
    if i < total {
        let h = i / head_dim;
        let g = logit[h];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

pub fn launch_short_conv(
    client: &Client,
    bcx: &Handle,
    state: &Handle,
    conv: &Handle,
    out: &Handle,
    channels: usize,
    kk: usize,
) {
    let (count, block) = grid(channels);
    short_conv::launch(
        client,
        count,
        block,
        arg(bcx, 3 * channels),
        arg(state, (kk - 1) * channels),
        arg(conv, channels * kk),
        arg(out, channels),
        channels,
        kk,
    );
}

pub fn launch_rope_norm(
    client: &Client,
    x: &Handle,
    freq: &Handle,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    let pairs = rope_dim / 2;
    let (count, block) = grid(n_heads * pairs);
    rope_norm::launch(
        client,
        count,
        block,
        arg(x, n_heads * head_dim),
        arg(freq, pairs),
        n_heads,
        head_dim,
        rope_dim,
        pos,
        theta,
    );
}

pub fn launch_head_gate(
    client: &Client,
    attn: &Handle,
    logit: &Handle,
    out: &Handle,
    n_heads: usize,
    head_dim: usize,
) {
    let total = n_heads * head_dim;
    let (count, block) = grid(total);
    head_gate::launch(
        client,
        count,
        block,
        arg(attn, total),
        arg(logit, n_heads),
        arg(out, total),
        n_heads,
        head_dim,
    );
}

/// The whole chunk of [`short_conv`]. One lane owns a channel and walks the
/// tokens in order, because token `t` reads the state token `t - 1` just wrote.
#[cube(launch)]
pub fn short_conv_chunk(
    bcx: &[f32],
    state: &mut [f32],
    conv: &[f32],
    out: &mut [f32],
    channels: usize,
    kk: usize,
    count: usize,
) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c < channels {
        let km1 = kk - 1usize;
        let mut t = 0usize;
        while t < count {
            let base = t * 3usize * channels;
            let bx = bcx[base + c] * bcx[base + 2usize * channels + c];
            let mut acc = 0.0f32;
            let mut j = 0usize;
            while j < km1 {
                acc += state[j * channels + c] * conv[c * kk + j];
                j += 1usize;
            }
            acc += bx * conv[c * kk + km1];
            out[t * channels + c] = bcx[base + channels + c] * acc;
            let mut s = 0usize;
            while s + 1usize < km1 {
                state[s * channels + c] = state[(s + 1usize) * channels + c];
                s += 1usize;
            }
            if km1 > 0usize {
                state[(km1 - 1usize) * channels + c] = bx;
            }
            t += 1usize;
        }
    }
}

/// RMS-norm and interleaved RoPE for every token of a chunk, in place.
/// One 64-lane cube is one head of one token. `x` is `[count, n_heads, head_dim]`.
#[cube(launch)]
pub fn rms_rope_batch(
    x: &mut [f32],
    w: &[f32],
    freq: &[f32],
    count: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    theta: f32,
    eps: f32,
) {
    let head = CUBE_POS_X as usize;
    let token = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if head < n_heads && token < count {
        let base = (token * n_heads + head) * head_dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < head_dim {
            let v = x[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(head_dim) + eps);
        let mut i = lane;
        while i < head_dim {
            x[base + i] = x[base + i] * inv * w[i];
            i += 64usize;
        }
        // A RoPE pair sits on two lanes, so every lane has to see the scaled values.
        sync_cube();
        let pos = start + token;
        let pairs = rope_dim / 2usize;
        let mut p = lane;
        while p < pairs {
            let angle = f32::cast_from(pos)
                / (f32::powf(theta, 2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim))
                    * freq[p]);
            let c = f32::cos(angle);
            let s = f32::sin(angle);
            let pair = base + 2usize * p;
            let x0 = x[pair];
            let x1 = x[pair + 1usize];
            x[pair] = x0 * c - x1 * s;
            x[pair + 1usize] = x0 * s + x1 * c;
            p += 64usize;
        }
    }
}

/// Copy a chunk of K and V into the cache at positions `start..start+count`.
#[cube(launch)]
pub fn kv_store_batch(
    k: &[f32],
    v: &[f32],
    kcache: &mut [f32],
    vcache: &mut [f32],
    count: usize,
    n_kv: usize,
    head_dim: usize,
    start: usize,
) {
    let row = n_kv * head_dim;
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let total = count * row;
    if i < total {
        let t = i / row;
        let e = i % row;
        let dst = (start + t) * row + e;
        kcache[dst] = k[i];
        vcache[dst] = v[i];
    }
}

/// `out[t, h, :] = attn[t, h, :] * sigmoid(logit[t, h])`.
#[cube(launch)]
pub fn head_gate_batch(
    attn: &[f32],
    logit: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let row = n_heads * head_dim;
    let total = count * row;
    if i < total {
        let t = i / row;
        let h = (i % row) / head_dim;
        let g = logit[t * n_heads + h];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

/// Sliding-window attention for a chunk. One 64-lane cube is one head of one
/// query, and it only dots keys in `pos+1-window .. pos`. `head_dim` is at most
/// 128, so each lane keeps two running outputs. Full-context layers use cubek
/// instead of this.
#[cube(launch)]
pub fn window_attn(
    q: &[f32],
    kcache: &[f32],
    vcache: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    start: usize,
    window: usize,
    scale: f32,
) {
    let head = CUBE_POS_X as usize;
    let token = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if head < n_heads && token < count {
        let pos = start + token;
        let n = pos + 1usize;
        let t0 = n.saturating_sub(window);
        let qbase = (token * n_heads + head) * head_dim;
        let kh = head / (n_heads / n_kv);
        #[allow(clippy::eq_op)]
        let zero = q[qbase] - q[qbase];
        let mut mx = zero - 1.0e30f32;
        let mut sum = zero;
        let mut a0 = zero;
        let mut a1 = zero;
        let d1 = lane + 64usize;
        for t in t0..n {
            let kbase = t * n_kv * head_dim + kh * head_dim;
            let mut dot = zero;
            let mut d = lane;
            while d < head_dim {
                dot += q[qbase + d] * kcache[kbase + d];
                d += 64usize;
            }
            let s = plane_sum(dot) * scale;
            let mut m2 = mx;
            if s > mx {
                m2 = s;
            }
            let alpha = (mx - m2).exp();
            let p = (s - m2).exp();
            sum = sum * alpha + p;
            if lane < head_dim {
                a0 = a0 * alpha + p * vcache[kbase + lane];
            }
            if d1 < head_dim {
                a1 = a1 * alpha + p * vcache[kbase + d1];
            }
            mx = m2;
        }
        let inv = 1.0f32 / sum;
        if lane < head_dim {
            out[qbase + lane] = a0 * inv;
        }
        if d1 < head_dim {
            out[qbase + d1] = a1 * inv;
        }
    }
}

pub fn launch_short_conv_chunk(
    client: &Client,
    bcx: &Handle,
    state: &Handle,
    conv: &Handle,
    out: &Handle,
    channels: usize,
    kk: usize,
    count: usize,
) {
    let (grid, block) = grid(channels);
    short_conv_chunk::launch(
        client,
        grid,
        block,
        arg(bcx, count * 3 * channels),
        arg(state, (kk - 1) * channels),
        arg(conv, channels * kk),
        arg(out, count * channels),
        channels,
        kk,
        count,
    );
}

pub fn launch_rms_rope_batch(
    client: &Client,
    x: &Handle,
    w: &Handle,
    freq: &Handle,
    count: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    theta: f32,
    eps: f32,
) {
    rms_rope_batch::launch(
        client,
        CubeCount::Static(n_heads as u32, count as u32, 1),
        CubeDim::new_1d(64),
        arg(x, count * n_heads * head_dim),
        arg(w, head_dim),
        arg(freq, rope_dim / 2),
        count,
        n_heads,
        head_dim,
        rope_dim,
        start,
        theta,
        eps,
    );
}

pub fn launch_kv_store_batch(
    client: &Client,
    k: &Handle,
    v: &Handle,
    kcache: &Handle,
    vcache: &Handle,
    count: usize,
    n_kv: usize,
    head_dim: usize,
    start: usize,
    cache_len: usize,
) {
    let n = count * n_kv * head_dim;
    let (grid, block) = grid(n);
    kv_store_batch::launch(
        client,
        grid,
        block,
        arg(k, n),
        arg(v, n),
        arg(kcache, cache_len),
        arg(vcache, cache_len),
        count,
        n_kv,
        head_dim,
        start,
    );
}

pub fn launch_head_gate_batch(
    client: &Client,
    attn: &Handle,
    logit: &Handle,
    out: &Handle,
    count: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let total = count * n_heads * head_dim;
    let (grid, block) = grid(total);
    head_gate_batch::launch(
        client,
        grid,
        block,
        arg(attn, total),
        arg(logit, count * n_heads),
        arg(out, total),
        count,
        n_heads,
        head_dim,
    );
}

pub fn launch_window_attn(
    client: &Client,
    q: &Handle,
    kcache: &Handle,
    vcache: &Handle,
    out: &Handle,
    count: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    start: usize,
    window: usize,
    scale: f32,
    cache_len: usize,
) {
    assert!(
        head_dim <= 128 && n_kv > 0 && n_heads.is_multiple_of(n_kv),
        "window attn head_dim={head_dim} heads={n_heads} kv={n_kv}"
    );
    window_attn::launch(
        client,
        CubeCount::Static(n_heads as u32, count as u32, 1),
        CubeDim::new_1d(64),
        arg(q, count * n_heads * head_dim),
        arg(kcache, cache_len),
        arg(vcache, cache_len),
        arg(out, count * n_heads * head_dim),
        count,
        n_heads,
        n_kv,
        head_dim,
        start,
        window,
        scale,
    );
}

/// Host short convolution, the reference [`short_conv`] is checked against.
#[cfg(test)]
pub fn short_conv_host(
    bcx: &[f32],
    state: &mut [f32],
    conv: &[f32],
    out: &mut [f32],
    channels: usize,
    kk: usize,
) {
    let km1 = kk - 1;
    for c in 0..channels {
        let bx = bcx[c] * bcx[2 * channels + c];
        let mut acc = 0.0f32;
        for j in 0..km1 {
            acc += state[j * channels + c] * conv[c * kk + j];
        }
        acc += bx * conv[c * kk + km1];
        out[c] = bcx[channels + c] * acc;
        for s in 0..km1.saturating_sub(1) {
            state[s * channels + c] = state[(s + 1) * channels + c];
        }
        if km1 > 0 {
            state[(km1 - 1) * channels + c] = bx;
        }
    }
}

/// Host interleaved RoPE, the reference [`rope_norm`] is checked against.
#[cfg(test)]
pub fn rope_norm_host(
    x: &mut [f32],
    freq: &[f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    let pairs = rope_dim / 2;
    for h in 0..n_heads {
        for p in 0..pairs {
            let angle = (pos as f32) / (theta.powf(2.0 * p as f32 / rope_dim as f32) * freq[p]);
            let (s, c) = angle.sin_cos();
            let base = h * head_dim + 2 * p;
            let x0 = x[base];
            let x1 = x[base + 1];
            x[base] = x0 * c - x1 * s;
            x[base + 1] = x0 * s + x1 * c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_conv_one_channel_matches_the_unrolled_taps() {
        // tap 0 oldest. state is [oldest, newer] = [2, 4], current B⊙X = 1.
        let bcx = [2.0f32, 3.0, 0.5];
        let mut state = [2.0f32, 4.0];
        let conv = [0.5f32, 0.25, 0.25];
        let mut out = [0.0f32];
        short_conv_host(&bcx, &mut state, &conv, &mut out, 1, 3);
        assert!((out[0] - 6.75).abs() < 1e-6, "{}", out[0]);
        assert_eq!(state, [4.0, 1.0]);
    }

    #[test]
    fn rope_norm_leaves_a_huge_divisor_unrotated() {
        let mut x = [1.0f32, 0.0, 3.0, 4.0];
        rope_norm_host(&mut x, &[1.0, 1.0e30], 1, 4, 4, 1, 10_000.0);
        let (s, c) = 1.0f32.sin_cos();
        assert!((x[0] - c).abs() < 1e-5, "{}", x[0]);
        assert!((x[1] - s).abs() < 1e-5, "{}", x[1]);
        assert_eq!(x[2], 3.0);
        assert_eq!(x[3], 4.0);
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn download(client: &Client, h: &Handle, n: usize) -> Vec<f32> {
        let bytes: Vec<u8> = client.read_one(h.clone()).unwrap().to_vec();
        bytes
            .chunks_exact(4)
            .take(n)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn gpu_short_conv_and_rope_match_the_host() {
        let client = crate::probe_client();
        let bcx = [2.0f32, 3.0, 0.5];
        let state = [2.0f32, 4.0];
        let conv = [0.5f32, 0.25, 0.25];
        let bcx_h = client.create_from_slice(&f32_bytes(&bcx));
        let state_h = client.create_from_slice(&f32_bytes(&state));
        let conv_h = client.create_from_slice(&f32_bytes(&conv));
        let out_h = client.empty(4);
        launch_short_conv(&client, &bcx_h, &state_h, &conv_h, &out_h, 1, 3);
        let mut expect_state = state;
        let mut expect = [0.0f32];
        short_conv_host(&bcx, &mut expect_state, &conv, &mut expect, 1, 3);
        let got = download(&client, &out_h, 1);
        let got_state = download(&client, &state_h, 2);
        assert!((got[0] - expect[0]).abs() < 1e-5);
        assert!((got_state[0] - expect_state[0]).abs() < 1e-5);
        assert!((got_state[1] - expect_state[1]).abs() < 1e-5);

        let x = [1.0f32, 0.0, 3.0, 4.0];
        let freq = [1.0f32, 1.0e30];
        let xh = client.create_from_slice(&f32_bytes(&x));
        let fh = client.create_from_slice(&f32_bytes(&freq));
        launch_rope_norm(&client, &xh, &fh, 1, 4, 4, 1, 10_000.0);
        let mut expect_x = x;
        rope_norm_host(&mut expect_x, &freq, 1, 4, 4, 1, 10_000.0);
        let got_x = download(&client, &xh, 4);
        for (g, e) in got_x.iter().zip(&expect_x) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
    }
}
