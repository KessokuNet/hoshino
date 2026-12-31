//! RoPE, KV writes, attention, and LFM3 attention-adjacent wrappers.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use super::{arg, grid};

#[cube(launch)]
fn rope_apply(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let total = n_heads * pairs;
    if i < total {
        let h = i / pairs;
        let p = i % pairs;
        let base = h * head_dim;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base + p];
        let x1 = x[base + p + pairs];
        x[base + p] = x0 * c - x1 * s;
        x[base + p + pairs] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
fn rope_half_apply(
    x: &mut [f32],
    freq: &[f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let total = n_heads * pairs;
    if i < total {
        let h = i / pairs;
        let p = i % pairs;
        let base = h * head_dim;
        let angle = f32::cast_from(pos)
            / (f32::powf(theta, 2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim)) * freq[p]);
        let c = f32::cos(angle);
        let s = f32::sin(angle);
        let x0 = x[base + p];
        let x1 = x[base + p + pairs];
        x[base + p] = x0 * c - x1 * s;
        x[base + p + pairs] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
fn rope_apply_batch(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    count: usize,
    freq_base: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let per_tok = n_heads * pairs;
    if i < count * per_tok {
        let tok = i / per_tok;
        let rem = i % per_tok;
        let h = rem / pairs;
        let p = rem % pairs;
        let base = (tok * n_heads + h) * head_dim;
        let pos = start + tok;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base + p];
        let x1 = x[base + p + pairs];
        x[base + p] = x0 * c - x1 * s;
        x[base + p + pairs] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
fn rope_tail_apply(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    if i < n_heads * pairs {
        let h = i / pairs;
        let p = i % pairs;
        let base = h * head_dim + (head_dim - rope_dim) + 2usize * p;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base];
        let x1 = x[base + 1usize];
        x[base] = x0 * c - x1 * s;
        x[base + 1usize] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
fn rope_tail_apply_batch(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start: usize,
    count: usize,
    freq_base: f32,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let pairs = rope_dim / 2usize;
    let per_tok = n_heads * pairs;
    if i < count * per_tok {
        let tok = i / per_tok;
        let rem = i % per_tok;
        let h = rem / pairs;
        let p = rem % pairs;
        let base = (tok * n_heads + h) * head_dim + (head_dim - rope_dim) + 2usize * p;
        let pos = start + tok;
        let theta = f32::cast_from(pos)
            / f32::powf(
                freq_base,
                2.0f32 * f32::cast_from(p) / f32::cast_from(rope_dim),
            );
        let c = f32::cos(theta);
        let s = f32::sin(theta);
        let x0 = x[base];
        let x1 = x[base + 1usize];
        x[base] = x0 * c - x1 * s;
        x[base + 1usize] = x0 * s + x1 * c;
    }
}

#[cube(launch)]
fn kv_store(
    k: &[f32],
    v: &[f32],
    kcache: &mut [f32],
    vcache: &mut [f32],
    pos: usize,
    n_kv: usize,
    head_dim: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_kv * head_dim {
        let off = pos * n_kv * head_dim + i;
        kcache[off] = k[i];
        vcache[off] = v[i];
    }
}

#[cube(launch)]
fn kv_store_chunk(
    k: &[f32],
    v: &[f32],
    kcache: &mut [f32],
    vcache: &mut [f32],
    pos0: usize,
    row: usize,
    count: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < count * row {
        let off = pos0 * row + i;
        kcache[off] = k[i];
        vcache[off] = v[i];
    }
}

#[cube(launch)]
fn attn_scores(
    q: &[f32],
    kcache: &[f32],
    scores: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads && t < seq_len && t >= t0 {
        let kh = h / (n_heads / n_kv);
        let qbase = h * head_dim;
        let kbase = t * n_kv * head_dim + kh * head_dim;
        let mut acc = 0.0f32;
        let mut d = lane;
        while d < head_dim {
            acc += q[qbase + d] * kcache[kbase + d];
            d += 64usize;
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            scores[h * ctx + t] = s * scale;
        }
    }
}

#[cube(launch)]
fn attn_softmax(scores: &mut [f32], n_heads: usize, seq_len: usize, ctx: usize, t0: usize) {
    let h = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * ctx;
        let mut mx = scores[base + t0];
        for t in (t0 + 1usize)..seq_len {
            let v = scores[base + t];
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for t in t0..seq_len {
            let e = (scores[base + t] - mx).exp();
            scores[base + t] = e;
            sum += e;
        }
        let inv = 1.0f32 / sum;
        for t in t0..seq_len {
            scores[base + t] *= inv;
        }
    }
}

#[cube(launch)]
fn attn_output(
    scores: &[f32],
    vcache: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_heads * head_dim {
        let h = i / head_dim;
        let d = i % head_dim;
        let kh = h / (n_heads / n_kv);
        let mut acc = 0.0f32;
        for t in t0..seq_len {
            acc += scores[h * ctx + t] * vcache[t * n_kv * head_dim + kh * head_dim + d];
        }
        out[i] = acc;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn flash_prefill(
    q: &[f32],
    kcache: &[f32],
    vcache: &[f32],
    khost: &[f32],
    vhost: &[f32],
    out: &mut [f32],
    n_heads: usize,
    n_kv: usize,
    gpu_rows: usize,
    seq_len: usize,
    n_queries: usize,
    scale: f32,
) {
    let qblocks = (n_queries + 7usize) / 8usize;
    let wg = CUBE_POS_X as usize;
    let kvh = wg / qblocks;
    let qb = wg % qblocks;
    let tid = UNIT_POS_X as usize;
    let group = tid / 64usize;
    let lane = tid % 64usize;
    let start = seq_len - n_queries;

    let mut k_s = Shared::<[f32]>::new_slice(2056usize);
    let mut v_s = Shared::<[f32]>::new_slice(2056usize);
    let mut p_s = Shared::<[f32]>::new_slice(256usize);
    let mut m_s = Shared::<[f32]>::new_slice(32usize);
    let mut l_s = Shared::<[f32]>::new_slice(32usize);
    let mut a_s = Shared::<[f32]>::new_slice(32usize);

    if tid < 32usize {
        m_s[tid] = -1.0e30f32;
        l_s[tid] = 0.0f32;
        a_s[tid] = 1.0f32;
    }
    let mut qreg = Array::<f32>::new(32usize);
    #[unroll]
    for r in 0..8usize {
        let gidx = qb * 8usize + r;
        if gidx < n_queries {
            let qh = kvh * 4usize + group;
            let base = (gidx * n_heads + qh) * 256usize;
            #[unroll]
            for j in 0..4usize {
                qreg[r * 4usize + j] = q[base + lane + j * 64usize];
            }
        } else {
            #[unroll]
            for j in 0..4usize {
                qreg[r * 4usize + j] = 0.0f32;
            }
        }
    }

    let qmax = if qb * 8usize + 7usize >= n_queries {
        n_queries - qb * 8usize - 1usize
    } else {
        7usize
    };
    let max_attended = start + qb * 8usize + qmax + 1usize;
    let mut acc = Array::<f32>::new(32usize);
    let mut vreg = Array::<f32>::new(4usize);
    let mut t0 = 0usize;
    while t0 < max_attended {
        let remkeys = max_attended - t0;
        let klen = if remkeys > 8usize { 8usize } else { remkeys };
        let mut kk = 0usize;
        while kk < klen {
            let t = t0 + kk;
            if t < gpu_rows {
                let idx = (t * n_kv + kvh) * 256usize + tid;
                k_s[kk * 257usize + tid] = kcache[idx];
                v_s[kk * 257usize + tid] = vcache[idx];
            } else {
                let idx = ((t - gpu_rows) * n_kv + kvh) * 256usize + tid;
                k_s[kk * 257usize + tid] = khost[idx];
                v_s[kk * 257usize + tid] = vhost[idx];
            }
            kk += 1usize;
        }
        sync_cube();

        let mut kk = 0usize;
        while kk < klen {
            let t = t0 + kk;
            #[unroll]
            for r in 0..8usize {
                let row = group * 8usize + r;
                let gidx = qb * 8usize + r;
                let attended = start + gidx + 1usize;
                if gidx < n_queries && t < attended {
                    let mut dot = 0.0f32;
                    #[unroll]
                    for j in 0..4usize {
                        dot += qreg[r * 4usize + j] * k_s[kk * 257usize + lane + j * 64usize];
                    }
                    let s = plane_sum(dot);
                    if lane == 0usize {
                        p_s[kk * 32usize + row] = s * scale;
                    }
                } else {
                    if lane == 0usize {
                        p_s[kk * 32usize + row] = -1.0e30f32;
                    }
                }
            }
            kk += 1usize;
        }
        sync_cube();

        if tid < 32usize {
            let r = tid;
            let rqi = r % 8usize;
            let rgidx = qb * 8usize + rqi;
            a_s[r] = 1.0f32;
            if rgidx < n_queries {
                let attended = start + rgidx + 1usize;
                if attended > t0 {
                    let remvk = attended - t0;
                    let vk = if remvk > klen { klen } else { remvk };
                    let mut tilem = p_s[r];
                    let mut k = 1usize;
                    while k < vk {
                        let sv = p_s[k * 32usize + r];
                        if sv > tilem {
                            tilem += sv - tilem;
                        }
                        k += 1usize;
                    }
                    let oldm = m_s[r];
                    let newm = if tilem > oldm { tilem } else { oldm };
                    let oldl = l_s[r];
                    let alpha = if oldl > 0.0f32 {
                        (oldm - newm).exp()
                    } else {
                        0.0f32
                    };
                    let mut sum = 0.0f32;
                    let mut kk2 = 0usize;
                    while kk2 < vk {
                        let e = (p_s[kk2 * 32usize + r] - newm).exp();
                        p_s[kk2 * 32usize + r] = e;
                        sum += e;
                        kk2 += 1usize;
                    }
                    m_s[r] = newm;
                    l_s[r] = oldl * alpha + sum;
                    a_s[r] = alpha;
                }
            }
        }
        sync_cube();

        #[unroll]
        for r in 0..8usize {
            let row = group * 8usize + r;
            let alpha = a_s[row];
            #[unroll]
            for j in 0..4usize {
                acc[r * 4usize + j] *= alpha;
            }
        }
        let mut kk = 0usize;
        while kk < klen {
            let t = t0 + kk;
            #[unroll]
            for j in 0..4usize {
                vreg[j] = v_s[kk * 257usize + lane + j * 64usize];
            }
            #[unroll]
            for r in 0..8usize {
                let gidx = qb * 8usize + r;
                let attended = start + gidx + 1usize;
                if gidx < n_queries && t < attended {
                    let p = p_s[kk * 32usize + group * 8usize + r];
                    #[unroll]
                    for j in 0..4usize {
                        acc[r * 4usize + j] += p * vreg[j];
                    }
                }
            }
            kk += 1usize;
        }
        sync_cube();
        t0 += 8usize;
    }

    #[unroll]
    for r in 0..8usize {
        let row = group * 8usize + r;
        let gidx = qb * 8usize + r;
        if gidx < n_queries {
            let l = l_s[row];
            let inv = if l > 0.0f32 { 1.0f32 / l } else { 0.0f32 };
            let qh = kvh * 4usize + group;
            let base = (gidx * n_heads + qh) * 256usize;
            #[unroll]
            for j in 0..4usize {
                out[base + lane + j * 64usize] = acc[r * 4usize + j] * inv;
            }
        }
    }
}

#[cube(launch)]
fn attn_scores_paged(
    q: &[f32],
    kcache: &[f32],
    scores: &mut [f32],
    table: &[u32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    scale: f32,
    t0: usize,
    block_tokens: usize,
) {
    let t = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads && t < seq_len && t >= t0 {
        let kh = h / (n_heads / n_kv);
        let slot = table[t / block_tokens] as usize;
        let off = t % block_tokens;
        let kbase = (slot * block_tokens + off) * n_kv * head_dim + kh * head_dim;
        let mut acc = 0.0f32;
        let mut d = lane;
        while d < head_dim {
            acc += q[h * head_dim + d] * kcache[kbase + d];
            d += 64usize;
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            scores[h * ctx + t] = s * scale;
        }
    }
}

#[cube(launch)]
fn attn_output_paged(
    scores: &[f32],
    vcache: &[f32],
    out: &mut [f32],
    table: &[u32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    seq_len: usize,
    ctx: usize,
    t0: usize,
    block_tokens: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_heads * head_dim {
        let h = i / head_dim;
        let d = i % head_dim;
        let kh = h / (n_heads / n_kv);
        let mut acc = 0.0f32;
        let mut t = t0;
        while t < seq_len {
            let slot = table[t / block_tokens] as usize;
            let off = t % block_tokens;
            let vbase = (slot * block_tokens + off) * n_kv * head_dim + kh * head_dim + d;
            acc += scores[h * ctx + t] * vcache[vbase];
            t += 1usize;
        }
        out[i] = acc;
    }
}

#[cube(launch)]
fn attn_gate(attn: &[f32], qfull: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_heads * head_dim {
        let h = i / head_dim;
        let d = i % head_dim;
        let g = qfull[h * 2usize * head_dim + head_dim + d];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

#[cube(launch)]
fn attn_gate_batch(
    attn: &[f32],
    qfull: &[f32],
    out: &mut [f32],
    count: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let q_rows = n_heads * head_dim;
    if i < count * q_rows {
        let tok = i / q_rows;
        let rem = i % q_rows;
        let h = rem / head_dim;
        let d = rem % head_dim;
        let g = qfull[tok * 2usize * q_rows + h * 2usize * head_dim + head_dim + d];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        out[i] = attn[i] * sig;
    }
}

impl super::Ops {
    /// Half-split RoPE: element `p` turns with `p + rope_dim/2`, divided by `freq[p]`.
    pub fn rope_half(
        client: &Client,
        x: &Handle,
        freq: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        let (count, block) = grid(n_heads * (rope_dim / 2));
        rope_half_apply::launch(
            client,
            count,
            block,
            arg(x, n_heads * head_dim),
            arg(freq, rope_dim / 2),
            n_heads,
            head_dim,
            rope_dim,
            pos,
            theta,
        );
    }

    pub fn rope_apply(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) {
        let (count, block) = grid(n_heads * (rope_dim / 2));
        rope_apply::launch(
            client,
            count,
            block,
            arg(x, n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
        );
    }

    pub fn rope_tail_apply(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
    ) {
        let (count, block) = grid(n_heads * (rope_dim / 2));
        rope_tail_apply::launch(
            client,
            count,
            block,
            arg(x, n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_apply_batch(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        start: usize,
        count: usize,
        freq_base: f32,
    ) {
        let total = count * n_heads * (rope_dim / 2);
        let (grid_count, block) = grid(total);
        rope_apply_batch::launch(
            client,
            grid_count,
            block,
            arg(x, count * n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            start,
            count,
            freq_base,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_tail_apply_batch(
        client: &Client,
        x: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        start: usize,
        count: usize,
        freq_base: f32,
    ) {
        let total = count * n_heads * rope_dim / 2;
        let (grid_count, block) = grid(total);
        rope_tail_apply_batch::launch(
            client,
            grid_count,
            block,
            arg(x, count * n_heads * head_dim),
            n_heads,
            head_dim,
            rope_dim,
            start,
            count,
            freq_base,
        );
    }

    pub fn kv_store(
        client: &Client,
        k: &Handle,
        v: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        pos: usize,
        n_kv: usize,
        head_dim: usize,
        ctx: usize,
    ) {
        let total = n_kv * head_dim;
        let (count, block) = grid(total);
        kv_store::launch(
            client,
            count,
            block,
            arg(k, total),
            arg(v, total),
            arg(kcache, ctx * total),
            arg(vcache, ctx * total),
            pos,
            n_kv,
            head_dim,
        );
    }

    pub fn kv_store_chunk(
        client: &Client,
        k: &Handle,
        v: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        pos0: usize,
        row: usize,
        count: usize,
        capacity: usize,
    ) {
        let (grid_count, block) = grid(count * row);
        kv_store_chunk::launch(
            client,
            grid_count,
            block,
            arg(k, count * row),
            arg(v, count * row),
            arg(kcache, capacity * row),
            arg(vcache, capacity * row),
            pos0,
            row,
            count,
        );
    }

    pub fn attn_scores(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        scores: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
    ) {
        attn_scores::launch(
            client,
            CubeCount::Static(seq_len as u32, n_heads as u32, 1),
            CubeDim::new_1d(64),
            arg(q, n_heads * head_dim),
            arg(kcache, ctx * n_kv * head_dim),
            arg(scores, n_heads * ctx),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
        );
    }

    pub fn attn_softmax(
        client: &Client,
        scores: &Handle,
        n_heads: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) {
        let (count, block) = grid(n_heads);
        attn_softmax::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            n_heads,
            seq_len,
            ctx,
            t0,
        );
    }

    pub fn attn_output(
        client: &Client,
        scores: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);
        attn_output::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            arg(vcache, ctx * n_kv * head_dim),
            arg(out, total),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_scores_paged(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        scores: &Handle,
        table: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        scale: f32,
        t0: usize,
        block_tokens: usize,
    ) {
        attn_scores_paged::launch(
            client,
            CubeCount::Static(seq_len as u32, n_heads as u32, 1),
            CubeDim::new_1d(64),
            arg(q, n_heads * head_dim),
            arg(kcache, ctx * n_kv * head_dim),
            arg(scores, n_heads * ctx),
            arg(table, 0),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            scale,
            t0,
            block_tokens,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_output_paged(
        client: &Client,
        scores: &Handle,
        vcache: &Handle,
        out: &Handle,
        table: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        ctx: usize,
        t0: usize,
        block_tokens: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);
        attn_output_paged::launch(
            client,
            count,
            block,
            arg(scores, n_heads * ctx),
            arg(vcache, ctx * n_kv * head_dim),
            arg(out, total),
            arg(table, 0),
            n_heads,
            n_kv,
            head_dim,
            seq_len,
            ctx,
            t0,
            block_tokens,
        );
    }

    pub fn attn_gate(
        client: &Client,
        attn: &Handle,
        qfull: &Handle,
        out: &Handle,
        n_heads: usize,
        head_dim: usize,
    ) {
        let total = n_heads * head_dim;
        let (count, block) = grid(total);
        attn_gate::launch(
            client,
            count,
            block,
            arg(attn, total),
            arg(qfull, n_heads * head_dim * 2),
            arg(out, total),
            n_heads,
            head_dim,
        );
    }

    pub fn attn_gate_batch(
        client: &Client,
        attn: &Handle,
        qfull: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        let q_rows = n_heads * head_dim;
        let (grid_count, block) = grid(count * q_rows);
        attn_gate_batch::launch(
            client,
            grid_count,
            block,
            arg(attn, count * q_rows),
            arg(qfull, count * 2 * q_rows),
            arg(out, count * q_rows),
            count,
            n_heads,
            head_dim,
        );
    }

    pub fn short_conv(
        client: &Client,
        bcx: &Handle,
        state: &Handle,
        conv: &Handle,
        out: &Handle,
        channels: usize,
        kk: usize,
    ) {
        crate::lfm3::launch_short_conv(client, bcx, state, conv, out, channels, kk);
    }

    pub fn short_conv_chunk(
        client: &Client,
        bcx: &Handle,
        state: &Handle,
        conv: &Handle,
        out: &Handle,
        channels: usize,
        kk: usize,
        count: usize,
    ) {
        crate::lfm3::launch_short_conv_chunk(client, bcx, state, conv, out, channels, kk, count);
    }

    pub fn rms_rope_batch(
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
        crate::lfm3::launch_rms_rope_batch(
            client, x, w, freq, count, n_heads, head_dim, rope_dim, start, theta, eps,
        );
    }

    pub fn kv_store_batch(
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
        crate::lfm3::launch_kv_store_batch(
            client, k, v, kcache, vcache, count, n_kv, head_dim, start, cache_len,
        );
    }

    pub fn head_sigmoid_batch(
        client: &Client,
        attn: &Handle,
        logit: &Handle,
        out: &Handle,
        count: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        crate::lfm3::launch_head_gate_batch(client, attn, logit, out, count, n_heads, head_dim);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn window_attn(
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
        crate::lfm3::launch_window_attn(
            client, q, kcache, vcache, out, count, n_heads, n_kv, head_dim, start, window, scale,
            cache_len,
        );
    }

    pub fn rope_norm(
        client: &Client,
        x: &Handle,
        freq: &Handle,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        crate::lfm3::launch_rope_norm(client, x, freq, n_heads, head_dim, rope_dim, pos, theta);
    }

    pub fn head_sigmoid(
        client: &Client,
        attn: &Handle,
        logit: &Handle,
        out: &Handle,
        n_heads: usize,
        head_dim: usize,
    ) {
        crate::lfm3::launch_head_gate(client, attn, logit, out, n_heads, head_dim);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_cubek(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        seq_len: usize,
        scale: f32,
        scratch: &mut crate::attention::DecodeScratch,
    ) -> Result<(), String> {
        crate::attention::decode_attention(
            client, q, kcache, vcache, out, n_heads, n_kv, head_dim, seq_len, scale, scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_cubek_prefill(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        n_queries: usize,
        seq_len: usize,
        scale: f32,
        scratch: &mut crate::attention::DecodeScratch,
    ) -> Result<(), String> {
        crate::attention::prefill_attention(
            client, q, kcache, vcache, out, n_heads, n_kv, head_dim, n_queries, seq_len, scale,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_prefill(
        client: &Client,
        q: &Handle,
        kcache: &Handle,
        vcache: &Handle,
        khost: &Handle,
        vhost: &Handle,
        out: &Handle,
        n_heads: usize,
        n_kv: usize,
        gpu_rows: usize,
        seq_len: usize,
        n_queries: usize,
        scale: f32,
    ) {
        let qblocks = n_queries.div_ceil(8);
        let workgroups = n_kv * qblocks;
        let count = CubeCount::Static(workgroups as u32, 1, 1);
        let block = CubeDim::new_1d(256);
        let host_rows = seq_len.saturating_sub(gpu_rows);
        flash_prefill::launch(
            client,
            count,
            block,
            arg(q, n_queries * n_heads * 256),
            arg(kcache, gpu_rows * n_kv * 256),
            arg(vcache, gpu_rows * n_kv * 256),
            arg(khost, host_rows * n_kv * 256),
            arg(vhost, host_rows * n_kv * 256),
            arg(out, n_queries * n_heads * 256),
            n_heads,
            n_kv,
            gpu_rows,
            seq_len,
            n_queries,
            scale,
        );
    }
}
