//! Gated DeltaNet step, chunk, and norm kernels.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use super::{arg, grid};

#[cube(launch)]
fn conv1d_silu(
    qkv: &[f32],
    ring: &mut [f32],
    wconv: &[f32],
    qout: &mut [f32],
    kout: &mut [f32],
    vout: &mut [f32],
    pos: usize,
    channels: usize,
    key_dim: usize,
) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c < channels {
        let mut sum = 0.0f32;
        for k in 0..4usize {
            let w = wconv[c * 4usize + k];
            if k == 3usize {
                sum += w * qkv[c];
            } else if pos >= 3usize - k {
                let slot = (pos - (3usize - k)) & 3usize;
                sum += w * ring[slot * channels + c];
            }
        }
        ring[(pos & 3usize) * channels + c] = qkv[c];
        let v = sum / (1.0f32 + (-sum).exp());
        if c < key_dim {
            qout[c] = v;
        } else if c < key_dim * 2usize {
            kout[c - key_dim] = v;
        } else {
            vout[c - key_dim * 2usize] = v;
        }
    }
}

#[cube(launch)]
fn gdn_gates(
    beta_in: &[f32],
    alpha_in: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    decay: &mut [f32],
    beta: &mut [f32],
    n_heads: usize,
) {
    let h = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if h < n_heads {
        let b = beta_in[h];
        beta[h] = 1.0f32 / (1.0f32 + (-b).exp());
        let x = alpha_in[h] + dt_bias[h];
        let sp = if x > 0.0f32 {
            x + (1.0f32 + (-x).exp()).ln()
        } else {
            (1.0f32 + x.exp()).ln()
        };
        decay[h] = (sp * a[h]).exp();
    }
}

#[cube(launch)]
fn gdn_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    decay: &[f32],
    beta: &[f32],
    n_v_heads: usize,
    n_k_heads: usize,
    head_dim: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n_v_heads * head_dim {
        let hv = i / head_dim;
        let hd = i % head_dim;
        let qh = hv % n_k_heads;
        let d = decay[hv];
        let b = beta[hv];
        let sbase = hv * head_dim * head_dim;
        let mut kv_mem = 0.0f32;
        for kk in 0..head_dim {
            kv_mem += state[sbase + kk * head_dim + hd] * d * k[qh * head_dim + kk];
        }
        let delta = (v[i] - kv_mem) * b;
        let mut acc = 0.0f32;
        for kk in 0..head_dim {
            let idx = sbase + kk * head_dim + hd;
            let s_new = state[idx] * d + k[qh * head_dim + kk] * delta;
            state[idx] = s_new;
            acc += s_new * q[qh * head_dim + kk];
        }
        out[i] = acc;
    }
}

#[cube(launch)]
fn gdn_norm_fused(
    y: &[f32],
    weight: &[f32],
    z: &[f32],
    out: &mut [f32],
    n_heads: usize,
    dim: usize,
    eps: f32,
    gate_sigmoid: u32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_heads {
        let base = h * dim;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < dim {
            let v = y[base + i];
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
        let mut i = lane;
        while i < dim {
            let g = z[base + i];
            let e = 1.0f32 + (-g).exp();
            let gate = if gate_sigmoid == 0u32 {
                g / e
            } else {
                1.0f32 / e
            };
            out[base + i] = y[base + i] * inv * weight[i] * gate;
            i += 64usize;
        }
    }
}

#[cube(launch)]
fn gdn_chunk(
    qkv: &[f32],
    z: &[f32],
    beta_in: &[f32],
    alpha_in: &[f32],
    ring: &mut [f32],
    wconv: &[f32],
    dt_bias: &[f32],
    a: &[f32],
    state: &mut [f32],
    norm_w: &[f32],
    out: &mut [f32],
    start: usize,
    count: usize,
    channels: usize,
    key_dim: usize,
    n_v_heads: usize,
    eps: f32,
    qscale: f32,
    gate_sigmoid: u32,
) {
    let hv = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let dim = 128usize;
    let qh = hv % 16usize;
    let mut rq = Shared::<[f32]>::new_slice(512usize);
    let mut rk = Shared::<[f32]>::new_slice(512usize);
    let mut rv = Shared::<[f32]>::new_slice(512usize);
    let mut qv = Shared::<[f32]>::new_slice(128usize);
    let mut kv = Shared::<[f32]>::new_slice(128usize);
    let mut vv = Shared::<[f32]>::new_slice(128usize);
    let mut yv = Shared::<[f32]>::new_slice(128usize);
    let mut sc = Shared::<[f32]>::new_slice(8usize);

    if hv < n_v_heads && d < dim {
        for slot in 0..4usize {
            let base = slot * channels;
            rq[slot * dim + d] = ring[base + qh * dim + d];
            rk[slot * dim + d] = ring[base + key_dim + qh * dim + d];
            rv[slot * dim + d] = ring[base + key_dim * 2usize + hv * dim + d];
        }
        sync_cube();

        for t in 0..count {
            let pos = start + t;
            let src = t * channels;
            let cq = qkv[src + qh * dim + d];
            let ck = qkv[src + key_dim + qh * dim + d];
            let cv = qkv[src + key_dim * 2usize + hv * dim + d];
            let qc = qh * dim + d;
            let kc = key_dim + qh * dim + d;
            let vc = key_dim * 2usize + hv * dim + d;

            let mut sq = 0.0f32;
            let mut sk = 0.0f32;
            let mut sv = 0.0f32;
            for k in 0..4usize {
                let wq = wconv[qc * 4usize + k];
                let wk = wconv[kc * 4usize + k];
                let wv = wconv[vc * 4usize + k];
                if k == 3usize {
                    sq += wq * cq;
                    sk += wk * ck;
                    sv += wv * cv;
                } else if pos >= 3usize - k {
                    let slot = (pos - (3usize - k)) & 3usize;
                    sq += wq * rq[slot * dim + d];
                    sk += wk * rk[slot * dim + d];
                    sv += wv * rv[slot * dim + d];
                }
            }
            let slot_now = pos & 3usize;
            rq[slot_now * dim + d] = cq;
            rk[slot_now * dim + d] = ck;
            rv[slot_now * dim + d] = cv;
            qv[d] = sq / (1.0f32 + (-sq).exp());
            kv[d] = sk / (1.0f32 + (-sk).exp());
            vv[d] = sv / (1.0f32 + (-sv).exp());
            sync_cube();

            if d == 0usize {
                let mut sumq = 0.0f32;
                let mut sumk = 0.0f32;
                for i in 0..dim {
                    sumq += qv[i] * qv[i];
                    sumk += kv[i] * kv[i];
                }
                sc[0] = qscale / f32::sqrt(sumq + eps);
                sc[1] = 1.0f32 / f32::sqrt(sumk + eps);
                let b = beta_in[t * n_v_heads + hv];
                sc[3] = 1.0f32 / (1.0f32 + (-b).exp());
                let x = alpha_in[t * n_v_heads + hv] + dt_bias[hv];
                let sp = if x > 0.0f32 {
                    x + (1.0f32 + (-x).exp()).ln()
                } else {
                    (1.0f32 + x.exp()).ln()
                };
                sc[2] = (sp * a[hv]).exp();
            }
            sync_cube();
            qv[d] *= sc[0];
            kv[d] *= sc[1];
            let decay = sc[2];
            let beta = sc[3];
            sync_cube();

            let sbase = hv * dim * dim;
            let mut kv_mem = 0.0f32;
            for kk in 0..32usize {
                let b = kk * 4usize;
                let s0 = state[sbase + b * dim + d];
                let s1 = state[sbase + (b + 1usize) * dim + d];
                let s2 = state[sbase + (b + 2usize) * dim + d];
                let s3 = state[sbase + (b + 3usize) * dim + d];
                kv_mem += s0 * decay * kv[b];
                kv_mem += s1 * decay * kv[b + 1usize];
                kv_mem += s2 * decay * kv[b + 2usize];
                kv_mem += s3 * decay * kv[b + 3usize];
            }
            let delta = (vv[d] - kv_mem) * beta;
            let mut acc = 0.0f32;
            for kk in 0..32usize {
                let b = kk * 4usize;
                let i0 = sbase + b * dim + d;
                let i1 = sbase + (b + 1usize) * dim + d;
                let i2 = sbase + (b + 2usize) * dim + d;
                let i3 = sbase + (b + 3usize) * dim + d;
                let n0 = state[i0] * decay + kv[b] * delta;
                let n1 = state[i1] * decay + kv[b + 1usize] * delta;
                let n2 = state[i2] * decay + kv[b + 2usize] * delta;
                let n3 = state[i3] * decay + kv[b + 3usize] * delta;
                state[i0] = n0;
                state[i1] = n1;
                state[i2] = n2;
                state[i3] = n3;
                acc += n0 * qv[b] + n1 * qv[b + 1usize] + n2 * qv[b + 2usize] + n3 * qv[b + 3usize];
            }
            yv[d] = acc;
            sync_cube();

            if d == 0usize {
                let mut sum = 0.0f32;
                for i in 0..dim {
                    let v = yv[i];
                    sum += v * v;
                }
                sc[4] = 1.0f32 / f32::sqrt(sum / f32::cast_from(dim) + eps);
            }
            sync_cube();
            let zi = z[t * n_v_heads * dim + hv * dim + d];
            let e = 1.0f32 + (-zi).exp();
            let gate = if gate_sigmoid == 0u32 {
                zi / e
            } else {
                1.0f32 / e
            };
            out[t * n_v_heads * dim + hv * dim + d] = yv[d] * sc[4] * norm_w[d] * gate;
            sync_cube();
        }

        for slot in 0..4usize {
            let base = slot * channels;
            if hv < 16usize {
                ring[base + qh * dim + d] = rq[slot * dim + d];
                ring[base + key_dim + qh * dim + d] = rk[slot * dim + d];
            }
            ring[base + key_dim * 2usize + hv * dim + d] = rv[slot * dim + d];
        }
    }
}

impl super::Ops {
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu(
        client: &Client,
        qkv: &Handle,
        ring: &Handle,
        wconv: &Handle,
        qout: &Handle,
        kout: &Handle,
        vout: &Handle,
        pos: usize,
        channels: usize,
        key_dim: usize,
    ) {
        let (count, block) = grid(channels);
        conv1d_silu::launch(
            client,
            count,
            block,
            arg(qkv, channels),
            arg(ring, 4 * channels),
            arg(wconv, 4 * channels),
            arg(qout, key_dim),
            arg(kout, key_dim),
            arg(vout, channels - 2 * key_dim),
            pos,
            channels,
            key_dim,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_gates(
        client: &Client,
        beta_in: &Handle,
        alpha_in: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        decay: &Handle,
        beta: &Handle,
        n_heads: usize,
    ) {
        let (count, block) = grid(n_heads);
        gdn_gates::launch(
            client,
            count,
            block,
            arg(beta_in, n_heads),
            arg(alpha_in, n_heads),
            arg(dt_bias, n_heads),
            arg(a, n_heads),
            arg(decay, n_heads),
            arg(beta, n_heads),
            n_heads,
        );
    }

    pub fn gdn_step(
        client: &Client,
        q: &Handle,
        k: &Handle,
        v: &Handle,
        state: &Handle,
        out: &Handle,
        decay: &Handle,
        beta: &Handle,
        n_v_heads: usize,
        n_k_heads: usize,
        head_dim: usize,
    ) {
        let total = n_v_heads * head_dim;
        let (count, block) = grid(total);
        gdn_step::launch(
            client,
            count,
            block,
            arg(q, total),
            arg(k, total),
            arg(v, total),
            arg(state, n_v_heads * head_dim * head_dim),
            arg(out, total),
            arg(decay, n_v_heads),
            arg(beta, n_v_heads),
            n_v_heads,
            n_k_heads,
            head_dim,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_norm(
        client: &Client,
        y: &Handle,
        _inv: &Handle,
        weight: &Handle,
        z: &Handle,
        out: &Handle,
        n_heads: usize,
        dim: usize,
        eps: f32,
        gate_sigmoid: u32,
    ) {
        gdn_norm_fused::launch(
            client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(64),
            arg(y, n_heads * dim),
            arg(weight, dim),
            arg(z, n_heads * dim),
            arg(out, n_heads * dim),
            n_heads,
            dim,
            eps,
            gate_sigmoid,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunk(
        client: &Client,
        qkv: &Handle,
        z: &Handle,
        beta_in: &Handle,
        alpha_in: &Handle,
        ring: &Handle,
        wconv: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        state: &Handle,
        norm_w: &Handle,
        out: &Handle,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) {
        crate::gdn::prefill(
            client,
            qkv,
            z,
            beta_in,
            alpha_in,
            ring,
            wconv,
            dt_bias,
            a,
            state,
            norm_w,
            out,
            start,
            count,
            channels,
            key_dim,
            n_v_heads,
            eps,
            qscale,
            gate_sigmoid,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_chunk_serial(
        client: &Client,
        qkv: &Handle,
        z: &Handle,
        beta_in: &Handle,
        alpha_in: &Handle,
        ring: &Handle,
        wconv: &Handle,
        dt_bias: &Handle,
        a: &Handle,
        state: &Handle,
        norm_w: &Handle,
        out: &Handle,
        start: usize,
        count: usize,
        channels: usize,
        key_dim: usize,
        n_v_heads: usize,
        eps: f32,
        qscale: f32,
        gate_sigmoid: u32,
    ) {
        gdn_chunk::launch(
            client,
            CubeCount::Static(n_v_heads as u32, 1, 1),
            CubeDim::new_1d(128),
            arg(qkv, count * channels),
            arg(z, count * n_v_heads * 128),
            arg(beta_in, count * n_v_heads),
            arg(alpha_in, count * n_v_heads),
            arg(ring, 4 * channels),
            arg(wconv, channels * 4),
            arg(dt_bias, n_v_heads),
            arg(a, n_v_heads),
            arg(state, n_v_heads * 128 * 128),
            arg(norm_w, 128),
            arg(out, count * n_v_heads * 128),
            start,
            count,
            channels,
            key_dim,
            n_v_heads,
            eps,
            qscale,
            gate_sigmoid,
        );
    }
}
