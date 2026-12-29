// Dory 2.0 kernels that Qwen's square Gated DeltaNet does not cover.
//
// The recurrent mixer is a Gated Delta Product: `m` rectangular Householder
// steps share one state, and only the first step decays it. The convolution
// mixes value, key and query into one channel vector. Both match
// `llama_model_dory2::graph::build_gdp` (shan18/llama.cpp `957aeb2`).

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

fn softplus(x: f32) -> f32 {
    if x > 0.0 {
        x + (1.0 + (-x).exp()).ln()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// One Gated Delta Product step sequence, the host image of [`gdp_step`].
///
/// `q` is `[n_k, sk]` (L2-normalized). `k` is `[m, n_k, sk]`. `v` is
/// `[m, n_v, sv]`. `beta` is the raw projection, `[m, n_v]`, sigmoid'd here.
/// `alpha`, `dt` and `a` are `[n_v]`; the decay `exp(softplus(alpha+dt)*a)`
/// applies on step 0 only. The read is `(q / sqrt(sk)) · state`; the state
/// itself is not scaled. `state` is `[n_v, sk, sv]` and is updated in place.
/// The returned vector is step `m - 1`'s output, `[n_v, sv]`.
pub fn gdp_product_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    dt: &[f32],
    a: &[f32],
    beta: &[f32],
    state: &mut [f32],
    n_v: usize,
    n_k: usize,
    sk: usize,
    sv: usize,
    m: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_v * sv];
    let group = n_v / n_k;
    for hv in 0..n_v {
        let kh = hv / group;
        let sbase = hv * sk * sv;
        let decay0 = softplus(alpha[hv] + dt[hv]).mul_add(a[hv], 0.0).exp();
        for step in 0..m {
            let d = if step == 0 { decay0 } else { 1.0 };
            let b = 1.0 / (1.0 + (-beta[step * n_v + hv]).exp());
            for hd in 0..sv {
                let mut kv = 0.0f32;
                for kk in 0..sk {
                    let s = state[sbase + kk * sv + hd] * d;
                    kv += s * k[(step * n_k + kh) * sk + kk];
                }
                let delta = (v[(step * n_v + hv) * sv + hd] - kv) * b;
                let mut acc = 0.0f32;
                for kk in 0..sk {
                    let idx = sbase + kk * sv + hd;
                    let s_new = state[idx] * d + k[(step * n_k + kh) * sk + kk] * delta;
                    state[idx] = s_new;
                    acc += s_new * q[kh * sk + kk];
                }
                if step + 1 == m {
                    let scale = 1.0 / (sk as f32).sqrt();
                    out[hv * sv + hd] = acc * scale;
                }
            }
        }
    }
    out
}

#[cube(launch)]
pub fn gdp_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    dt: &[f32],
    a: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_v: usize,
    n_k: usize,
    sk: usize,
    sv: usize,
    m: usize,
) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let total = n_v * sv;
    if i < total {
        let hv = i / sv;
        let hd = i % sv;
        let group = n_v / n_k;
        let kh = hv / group;
        let sbase = hv * sk * sv;
        let x = alpha[hv] + dt[hv];
        let sp = if x > 0.0f32 {
            x + (1.0f32 + (-x).exp()).ln()
        } else {
            (1.0f32 + x.exp()).ln()
        };
        let decay0 = (sp * a[hv]).exp();
        for step in 0..m {
            let d = if step == 0usize { decay0 } else { 1.0f32 };
            let braw = beta[step * n_v + hv];
            let b = 1.0f32 / (1.0f32 + (-braw).exp());
            let mut kv = 0.0f32;
            for kk in 0..sk {
                let s = state[sbase + kk * sv + hd] * d;
                kv += s * k[(step * n_k + kh) * sk + kk];
            }
            let delta = (v[(step * n_v + hv) * sv + hd] - kv) * b;
            let mut acc = 0.0f32;
            for kk in 0..sk {
                let idx = sbase + kk * sv + hd;
                let s_new = state[idx] * d + k[(step * n_k + kh) * sk + kk] * delta;
                state[idx] = s_new;
                acc += s_new * q[kh * sk + kk];
            }
            if step + 1usize == m {
                let scale = 1.0f32 / f32::sqrt(f32::cast_from(sk));
                out[i] = acc * scale;
            }
        }
    }
}

/// Depthwise conv of length `klen`, then SiLU. Weight `k` is `klen - 1` steps
/// back; the last weight multiplies the current sample. The ring keeps `klen`
/// past inputs.
#[cube(launch)]
pub fn conv_silu(
    x: &[f32],
    ring: &mut [f32],
    w: &[f32],
    out: &mut [f32],
    pos: usize,
    channels: usize,
    klen: usize,
) {
    let c = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if c < channels {
        let mut sum = 0.0f32;
        for k in 0..klen {
            let wt = w[c * klen + k];
            if k + 1usize == klen {
                sum += wt * x[c];
            } else {
                let age = klen - 1usize - k;
                if pos >= age {
                    let slot = (pos - age) % klen;
                    sum += wt * ring[slot * channels + c];
                }
            }
        }
        ring[(pos % klen) * channels + c] = x[c];
        out[c] = sum / (1.0f32 + (-sum).exp());
    }
}

/// `concat(v, k, q)` in the order the conv sections assume.
#[cube(launch)]
pub fn pack_gdp(v: &[f32], k: &[f32], q: &[f32], out: &mut [f32], vd: usize, kd: usize, m: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    let nv = m * vd;
    let nk = m * kd;
    let n = nv + nk + kd;
    if i < n {
        if i < nv {
            out[i] = v[i];
        } else if i < nv + nk {
            out[i] = k[i - nv];
        } else {
            out[i] = q[i - nv - nk];
        }
    }
}

/// Grouped RMS over `y * silu(z)`, then times `norm`.
///
/// The graph multiplies by the gate before the RMS (`build_gdp`), so the
/// norm sees the gated vector. `group` is `value_dim / n_k`.
#[cube(launch)]
pub fn gdp_out(
    y: &[f32],
    z: &[f32],
    norm: &[f32],
    out: &mut [f32],
    n_groups: usize,
    group: usize,
    eps: f32,
) {
    let h = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if h < n_groups {
        let base = h * group;
        let mut acc = 0.0f32;
        let mut i = lane;
        while i < group {
            let g = z[base + i];
            let silu = g / (1.0f32 + (-g).exp());
            let v = y[base + i] * silu;
            acc += v * v;
            i += 64usize;
        }
        let sum = plane_sum(acc);
        let inv = 1.0f32 / f32::sqrt(sum / f32::cast_from(group) + eps);
        let mut i = lane;
        while i < group {
            let g = z[base + i];
            let silu = g / (1.0f32 + (-g).exp());
            let v = y[base + i] * silu;
            out[base + i] = v * inv * norm[base + i];
            i += 64usize;
        }
    }
}

#[cube(launch)]
pub fn add_bias(out: &mut [f32], bias: &[f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] += bias[i];
    }
}

#[cube(launch)]
pub fn silu(x: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let v = x[i];
        out[i] = v / (1.0f32 + (-v).exp());
    }
}

#[cube(launch)]
pub fn relu2(x: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let v = f32::max(x[i], 0.0f32);
        out[i] = v * v;
    }
}

/// `out = x * (scale + 1) + shift`. The `+ 1` is `ggml_scale_bias(..., 1, 1)`.
#[cube(launch)]
pub fn film(x: &[f32], scale: &[f32], shift: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] = x[i] * (scale[i] + 1.0f32) + shift[i];
    }
}

/// `out = x * (gate + add)`. `add` is 1 on the first loop's exit gate and on
/// every layer gate, and 0 on later exit gates.
#[cube(launch)]
pub fn mul_shift(x: &[f32], gate: &[f32], out: &mut [f32], n: usize, add: f32) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] = x[i] * (gate[i] + add);
    }
}

#[cube(launch)]
pub fn mul(a: &[f32], b: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        out[i] = a[i] * b[i];
    }
}

/// `state += (cur - state) * beta * (gate + add)`.
#[cube(launch)]
pub fn state_mix(state: &mut [f32], cur: &[f32], beta: &[f32], gate: &[f32], n: usize, add: f32) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let s = state[i];
        state[i] = s + (cur[i] - s) * beta[i] * (gate[i] + add);
    }
}

#[cube(launch)]
pub fn sigmoid_mul(x: &[f32], alpha: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let v = x[i];
        out[i] = (1.0f32 / (1.0f32 + (-v).exp())) * alpha[i];
    }
}

#[cube(launch)]
pub fn softplus_k(x: &[f32], out: &mut [f32], n: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < n {
        let v = x[i];
        out[i] = if v > 0.0f32 {
            v + (1.0f32 + (-v).exp()).ln()
        } else {
            (1.0f32 + v.exp()).ln()
        };
    }
}

pub struct DoryKernels;

impl DoryKernels {
    pub fn gdp_step(
        client: &Client,
        q: &Handle,
        k: &Handle,
        v: &Handle,
        alpha: &Handle,
        dt: &Handle,
        a: &Handle,
        beta: &Handle,
        state: &Handle,
        out: &Handle,
        n_v: usize,
        n_k: usize,
        sk: usize,
        sv: usize,
        m: usize,
    ) {
        let (count, block) = grid(n_v * sv);

        gdp_step::launch(
            client,
            count,
            block,
            arg(q, n_k * sk),
            arg(k, m * n_k * sk),
            arg(v, m * n_v * sv),
            arg(alpha, n_v),
            arg(dt, n_v),
            arg(a, n_v),
            arg(beta, m * n_v),
            arg(state, n_v * sk * sv),
            arg(out, n_v * sv),
            n_v,
            n_k,
            sk,
            sv,
            m,
        );
    }

    pub fn conv_silu(
        client: &Client,
        x: &Handle,
        ring: &Handle,
        w: &Handle,
        out: &Handle,
        pos: usize,
        channels: usize,
        klen: usize,
    ) {
        let (count, block) = grid(channels);

        conv_silu::launch(
            client,
            count,
            block,
            arg(x, channels),
            arg(ring, klen * channels),
            arg(w, channels * klen),
            arg(out, channels),
            pos,
            channels,
            klen,
        );
    }

    pub fn pack_gdp(
        client: &Client,
        v: &Handle,
        k: &Handle,
        q: &Handle,
        out: &Handle,
        vd: usize,
        kd: usize,
        m: usize,
    ) {
        let n = m * vd + (m + 1) * kd;
        let (count, block) = grid(n);

        pack_gdp::launch(
            client,
            count,
            block,
            arg(v, m * vd),
            arg(k, m * kd),
            arg(q, kd),
            arg(out, n),
            vd,
            kd,
            m,
        );
    }

    pub fn gdp_out(
        client: &Client,
        y: &Handle,
        z: &Handle,
        norm: &Handle,
        out: &Handle,
        n_groups: usize,
        group: usize,
        eps: f32,
    ) {
        let count = CubeCount::Static(n_groups as u32, 1, 1);
        let block = CubeDim::new_1d(64);

        gdp_out::launch(
            client,
            count,
            block,
            arg(y, n_groups * group),
            arg(z, n_groups * group),
            arg(norm, n_groups * group),
            arg(out, n_groups * group),
            n_groups,
            group,
            eps,
        );
    }

    pub fn add_bias(client: &Client, out: &Handle, bias: &Handle, n: usize) {
        let (count, block) = grid(n);

        add_bias::launch(client, count, block, arg(out, n), arg(bias, n), n);
    }

    pub fn silu(client: &Client, x: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        silu::launch(client, count, block, arg(x, n), arg(out, n), n);
    }

    pub fn relu2(client: &Client, x: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        relu2::launch(client, count, block, arg(x, n), arg(out, n), n);
    }

    pub fn film(
        client: &Client,
        x: &Handle,
        scale: &Handle,
        shift: &Handle,
        out: &Handle,
        n: usize,
    ) {
        let (count, block) = grid(n);

        film::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(scale, n),
            arg(shift, n),
            arg(out, n),
            n,
        );
    }

    pub fn mul_shift(client: &Client, x: &Handle, gate: &Handle, out: &Handle, n: usize, add: f32) {
        let (count, block) = grid(n);

        mul_shift::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(gate, n),
            arg(out, n),
            n,
            add,
        );
    }

    pub fn mul(client: &Client, a: &Handle, b: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        mul::launch(client, count, block, arg(a, n), arg(b, n), arg(out, n), n);
    }

    pub fn state_mix(
        client: &Client,
        state: &Handle,
        cur: &Handle,
        beta: &Handle,
        gate: &Handle,
        n: usize,
        add: f32,
    ) {
        let (count, block) = grid(n);

        state_mix::launch(
            client,
            count,
            block,
            arg(state, n),
            arg(cur, n),
            arg(beta, n),
            arg(gate, n),
            n,
            add,
        );
    }

    pub fn sigmoid_mul(client: &Client, x: &Handle, alpha: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        sigmoid_mul::launch(
            client,
            count,
            block,
            arg(x, n),
            arg(alpha, n),
            arg(out, n),
            n,
        );
    }

    pub fn softplus(client: &Client, x: &Handle, out: &Handle, n: usize) {
        let (count, block) = grid(n);

        softplus_k::launch(client, count, block, arg(x, n), arg(out, n), n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_keeps_the_last_householder_and_decays_only_the_first() {
        let n_v = 2;
        let n_k = 1;
        let sk = 2;
        let sv = 2;
        let m = 2;
        let q = vec![1.0, 0.0];
        let k = vec![
            1.0, 0.0, // step 0, key head 0
            0.0, 1.0, // step 1
        ];
        let v = vec![
            1.0, 0.0, 0.0, 0.0, // step 0, two value heads
            0.0, 1.0, 0.0, 0.0, // step 1
        ];
        // softplus(0) = ln(2). a = 0 => decay 1. beta raw large => sigmoid ~ 1.
        let alpha = vec![0.0, 0.0];
        let dt = vec![0.0, 0.0];
        let a = vec![0.0, 0.0];
        let beta = vec![20.0, 20.0, 20.0, 20.0];
        let mut state = vec![0.0; n_v * sk * sv];
        let out = gdp_product_ref(
            &q, &k, &v, &alpha, &dt, &a, &beta, &mut state, n_v, n_k, sk, sv, m,
        );
        // Step 0 writes v along the first key row. Step 1's key is orthogonal
        // and its value is 0, so that row stays and the query reads it back.
        assert!((out[0] - 1.0 / 2.0f32.sqrt()).abs() < 1e-4, "{out:?}");
        assert!(out[1..].iter().all(|v| v.abs() < 1e-4), "{out:?}");
        assert!((state[0] - 1.0).abs() < 1e-4, "{state:?}");
    }

    #[test]
    #[ignore = "needs Vulkan GPU"]
    fn gdp_step_matches_host_on_vulkan() {
        let client = crate::probe_client();
        let n_v = 4;
        let n_k = 2;
        let sk = 4;
        let sv = 2;
        let m = 3;
        let q: Vec<f32> = (0..n_k * sk).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let k: Vec<f32> = (0..m * n_k * sk).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let v: Vec<f32> = (0..m * n_v * sv).map(|i| (i as f32) * 0.07 - 0.5).collect();
        let alpha = vec![0.2, -0.4, 0.0, 1.0];
        let dt = vec![0.1, 0.0, -0.2, 0.3];
        let a = vec![-0.5, -0.2, -1.0, -0.1];
        let beta: Vec<f32> = (0..m * n_v).map(|i| (i as f32) * 0.3 - 1.0).collect();
        let state0: Vec<f32> = (0..n_v * sk * sv).map(|i| (i as f32) * 0.01).collect();
        let mut host_state = state0.clone();
        let expect = gdp_product_ref(
            &q,
            &k,
            &v,
            &alpha,
            &dt,
            &a,
            &beta,
            &mut host_state,
            n_v,
            n_k,
            sk,
            sv,
            m,
        );
        let upload = |xs: &[f32]| {
            let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
            client.create_from_slice(&bytes)
        };
        let qh = upload(&q);
        let kh = upload(&k);
        let vh = upload(&v);
        let ah = upload(&alpha);
        let dh = upload(&dt);
        let a_h = upload(&a);
        let bh = upload(&beta);
        let sh = upload(&state0);
        let oh = client.empty(expect.len() * 4);
        DoryKernels::gdp_step(
            &client, &qh, &kh, &vh, &ah, &dh, &a_h, &bh, &sh, &oh, n_v, n_k, sk, sv, m,
        );
        let got = read_f32(&client, &oh, expect.len());
        let st = read_f32(&client, &sh, host_state.len());
        for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
            assert!((g - e).abs() < 1e-4, "out[{i}] {g} != {e}");
        }
        for (i, (g, e)) in st.iter().zip(&host_state).enumerate() {
            assert!((g - e).abs() < 1e-4, "state[{i}] {g} != {e}");
        }
    }

    fn read_f32(client: &Client, handle: &Handle, n: usize) -> Vec<f32> {
        let bytes = client.read_one(handle.clone()).unwrap().to_vec();
        bytes[..n * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}
