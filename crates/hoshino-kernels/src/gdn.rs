//! Chunked Gated DeltaNet for prefill.
//!
//! The serial update reads the 128×128 state twice per token. Infr's
//! `deltanet_chunked` instead takes 32 tokens at a time: one `[32, 32]`
//! lower-triangular solve, then a single state update. The math (their
//! shader, checked against the serial kernel) is
//!
//! ```text
//! g_t = a·softplus(α_t + dt_bias),   G_j = Σ_{l≤j} g_l
//! A[j][l] = β_j · e^{G_j−G_l} · (k̂_j·k̂_l)          l < j
//! R_j     = β_j · v_j − β_j · e^{G_j} · (k̂_jᵀ S)
//! Δ       = (I + A)⁻¹ R
//! y_j     = e^{G_j} · (q̂_jᵀ S) + Σ_{l≤j} e^{G_j−G_l} · (q̂_j·k̂_l) · Δ_l
//! S       ← e^{G_{c−1}} S + Σ_j e^{G_{c−1}−G_j} · k̂_j ⊗ Δ_j
//! ```
//!
//! Q and K are L2-normalised the way the serial kernel does it (epsilon inside
//! the square root, Q scaled by `qscale`). The output RMSNorm stays outside the
//! solve. The depthwise conv still runs token by token; it is a few multiplies
//! per channel, not the state scan.

use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;

use crate::ops::arg;

const DIM: usize = 128;
const CHUNK: usize = 32;
const COLS: usize = 32;

/// Conv + chunked solve + output norm. Replaces [`crate::ops::gdn_chunk`] on
/// the prefill path. Buffers have the same layout the serial kernel uses.
pub fn prefill(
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
) {
    assert!(
        count > 0 && key_dim % DIM == 0 && n_v_heads > 0,
        "gdn chunk count={count} key_dim={key_dim} heads={n_v_heads}"
    );
    let n_k = key_dim / DIM;
    let value_dim = n_v_heads * DIM;
    // Post-silu Q/K/V for this chunk. Dropped after the launches are recorded;
    // the queue holds the bindings.
    let q = client.empty(count * key_dim * 4);
    let k = client.empty(count * key_dim * 4);
    let v = client.empty(count * value_dim * 4);
    gdn_conv::launch(
        client,
        CubeCount::Static(n_v_heads as u32, 1, 1),
        CubeDim::new_1d(DIM as u32),
        arg(qkv, count * channels),
        arg(ring, 4 * channels),
        arg(wconv, channels * 4),
        arg(&q, count * key_dim),
        arg(&k, count * key_dim),
        arg(&v, count * value_dim),
        start,
        count,
        channels,
        key_dim,
        n_v_heads,
        n_k,
    );
    let nblk = DIM.div_ceil(COLS);
    gdn_solve::launch(
        client,
        CubeCount::Static((n_v_heads * nblk) as u32, 1, 1),
        CubeDim::new_1d(256),
        arg(&q, count * key_dim),
        arg(&k, count * key_dim),
        arg(&v, count * value_dim),
        arg(beta_in, count * n_v_heads),
        arg(alpha_in, count * n_v_heads),
        arg(a, n_v_heads),
        arg(dt_bias, n_v_heads),
        arg(state, n_v_heads * DIM * DIM),
        arg(out, count * value_dim),
        count,
        n_v_heads,
        n_k,
        eps,
        qscale,
    );
    gdn_out_norm::launch(
        client,
        CubeCount::Static((count * n_v_heads) as u32, 1, 1),
        CubeDim::new_1d(DIM as u32),
        arg(out, count * value_dim),
        arg(z, count * value_dim),
        arg(norm_w, DIM),
        count,
        n_v_heads,
        eps,
    );
}

#[cube]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Depthwise conv of width 4 and SiLU, one workgroup per value head. Q and K
/// are shared by a pair of value heads, so only the lower head writes them and
/// their ring slots.
#[cube(launch)]
fn gdn_conv(
    qkv: &[f32],
    ring: &mut [f32],
    wconv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    start: usize,
    count: usize,
    channels: usize,
    key_dim: usize,
    n_v_heads: usize,
    n_k: usize,
) {
    let hv = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    if hv < n_v_heads && d < DIM {
        let qh = hv % n_k;
        let write_k = hv < n_k;
        let q_off = qh * DIM + d;
        let k_off = key_dim + qh * DIM + d;
        let v_off = key_dim * 2usize + hv * DIM + d;
        for t in 0..count {
            let pos = start + t;
            let src = t * channels;
            let cv = qkv[src + v_off];
            let mut sv = 0.0f32;
            for tap in 0..4usize {
                let wv = wconv[v_off * 4usize + tap];
                if tap == 3usize {
                    sv += wv * cv;
                } else if pos >= 3usize - tap {
                    let slot = (pos - (3usize - tap)) & 3usize;
                    sv += wv * ring[slot * channels + v_off];
                }
            }
            // The paired value head owns the same Q/K channels. Reading them
            // here would race its ring writes.
            if write_k {
                let cq = qkv[src + q_off];
                let ck = qkv[src + k_off];
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                for tap in 0..4usize {
                    let wq = wconv[q_off * 4usize + tap];
                    let wk = wconv[k_off * 4usize + tap];
                    if tap == 3usize {
                        sq += wq * cq;
                        sk += wk * ck;
                    } else if pos >= 3usize - tap {
                        let slot = (pos - (3usize - tap)) & 3usize;
                        let base = slot * channels;
                        sq += wq * ring[base + q_off];
                        sk += wk * ring[base + k_off];
                    }
                }
                let base = (pos & 3usize) * channels;
                ring[base + q_off] = cq;
                ring[base + k_off] = ck;
                q[t * key_dim + q_off] = silu(sq);
                k[t * key_dim + q_off] = silu(sk);
            }
            let base = (pos & 3usize) * channels;
            ring[base + v_off] = cv;
            v[t * n_v_heads * DIM + hv * DIM + d] = silu(sv);
        }
    }
}

/// One workgroup owns one value head and 32 state columns, and walks the chunk
/// in blocks of 32 tokens. Columns of Δ are independent, so the `[32, 32]`
/// products are repeated per column block.
#[cube(launch)]
fn gdn_solve(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta_in: &[f32],
    alpha_in: &[f32],
    a: &[f32],
    dt_bias: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    rows: usize,
    n_v: usize,
    n_k: usize,
    eps: f32,
    qscale: f32,
) {
    let t = UNIT_POS_X as usize;
    let nblk = DIM / COLS;
    let h = CUBE_POS_X as usize / nblk;
    let blk = CUBE_POS_X as usize % nblk;
    let d0 = blk * COLS;
    let khid = h % n_k;
    let sbase = h * DIM * DIM;

    let mut kn = Shared::<[f32]>::new_slice(CHUNK * DIM);
    let mut qn = Shared::<[f32]>::new_slice(CHUNK * DIM);
    let mut aa = Shared::<[f32]>::new_slice(CHUNK * CHUNK);
    let mut dl = Shared::<[f32]>::new_slice(CHUNK * COLS);
    let mut gg = Shared::<[f32]>::new_slice(CHUNK);
    let mut bb = Shared::<[f32]>::new_slice(CHUNK);
    let mut gt = Shared::<[f32]>::new_slice(CHUNK);
    let mut wj = Shared::<[f32]>::new_slice(CHUNK);
    let mut nrm = Shared::<[f32]>::new_slice(CHUNK);
    let mut red = Shared::<[f32]>::new_slice(256usize);

    let nchunk = (rows + CHUNK - 1usize) / CHUNK;
    for chunk in 0..nchunk {
        let base = chunk * CHUNK;
        let c = if base + CHUNK <= rows {
            CHUNK
        } else {
            rows - base
        };

        // Names stay unique across the kernel: cubecl reuses a binding that
        // shadows another, and the token index was getting mixed with the
        // column index.
        let mut load_at = t;
        while load_at < c * DIM {
            let src_tok = load_at / DIM;
            let src_kd = load_at % DIM;
            let src = (base + src_tok) * n_k * DIM + khid * DIM + src_kd;
            kn[src_tok * DIM + src_kd] = k[src];
            qn[src_tok * DIM + src_kd] = q[src];
            load_at += 256usize;
        }
        sync_cube();

        let tok = t / 8usize;
        let lane = t % 8usize;
        let mut ks = 0.0f32;
        if tok < c {
            let mut k_kd = lane;
            while k_kd < DIM {
                let x = kn[tok * DIM + k_kd];
                ks += x * x;
                k_kd += 8usize;
            }
        }
        red[t] = ks;
        sync_cube();
        if lane == 0usize && tok < c {
            let mut ksum = 0.0f32;
            for kpart in 0..8usize {
                ksum += red[tok * 8usize + kpart];
            }
            nrm[tok] = f32::sqrt(ksum + eps);
        }
        sync_cube();
        let kinv = if tok < c { 1.0f32 / nrm[tok] } else { 0.0f32 };
        let mut qs = 0.0f32;
        if tok < c {
            let mut q_kd = lane;
            while q_kd < DIM {
                let x = qn[tok * DIM + q_kd];
                qs += x * x;
                q_kd += 8usize;
            }
        }
        red[t] = qs;
        sync_cube();
        if lane == 0usize && tok < c {
            let mut qsum = 0.0f32;
            for qpart in 0..8usize {
                qsum += red[tok * 8usize + qpart];
            }
            nrm[tok] = f32::sqrt(qsum + eps);
        }
        sync_cube();
        if tok < c {
            let qinv = qscale / nrm[tok];
            let mut n_kd = lane;
            while n_kd < DIM {
                kn[tok * DIM + n_kd] = kn[tok * DIM + n_kd] * kinv;
                qn[tok * DIM + n_kd] = qn[tok * DIM + n_kd] * qinv;
                n_kd += 8usize;
            }
        }
        sync_cube();

        if t < c {
            let ga = (base + t) * n_v + h;
            let b = beta_in[ga];
            bb[t] = 1.0f32 / (1.0f32 + (-b).exp());
            let x = alpha_in[ga] + dt_bias[h];
            let sp = if x > 0.0f32 {
                x + (1.0f32 + (-x).exp()).ln()
            } else {
                (1.0f32 + x.exp()).ln()
            };
            gt[t] = a[h] * sp;
        }
        sync_cube();
        if t == 0usize {
            let mut run = 0.0f32;
            for step in 0..c {
                run += gt[step];
                gg[step] = run;
            }
        }
        sync_cube();

        let mut dot_at = t;
        while dot_at < c * COLS {
            let r_row = dot_at / COLS;
            let r_d2 = dot_at % COLS;
            let r_col = d0 + r_d2;
            let mut ks0 = 0.0f32;
            let mut qs0 = 0.0f32;
            for r_kd in 0..DIM {
                let sv = state[sbase + r_kd * DIM + r_col];
                ks0 += kn[r_row * DIM + r_kd] * sv;
                qs0 += qn[r_row * DIM + r_kd] * sv;
            }
            let eg = gg[r_row].exp();
            let ob = (base + r_row) * n_v * DIM + h * DIM + r_col;
            dl[r_row * COLS + r_d2] = bb[r_row] * (v[ob] - eg * ks0);
            out[ob] = eg * qs0;
            dot_at += 256usize;
        }

        let mut a_at = t;
        while a_at < CHUNK * CHUNK {
            let a_row = a_at / CHUNK;
            let a_col = a_at % CHUNK;
            if a_row < c && a_col < a_row {
                let mut adot = 0.0f32;
                for a_kd in 0..DIM {
                    adot += kn[a_row * DIM + a_kd] * kn[a_col * DIM + a_kd];
                }
                aa[a_row * CHUNK + a_col] = bb[a_row] * (gg[a_row] - gg[a_col]).exp() * adot;
            }
            a_at += 256usize;
        }
        sync_cube();

        for solve_row in 1..c {
            if t < COLS {
                let mut sacc = dl[solve_row * COLS + t];
                for prev in 0..solve_row {
                    sacc -= aa[solve_row * CHUNK + prev] * dl[prev * COLS + t];
                }
                dl[solve_row * COLS + t] = sacc;
            }
            sync_cube();
        }

        let mut w_at = t;
        while w_at < CHUNK * CHUNK {
            let w_row = w_at / CHUNK;
            let w_col = w_at % CHUNK;
            if w_row < c && w_col <= w_row {
                let mut wdot = 0.0f32;
                for w_kd in 0..DIM {
                    wdot += qn[w_row * DIM + w_kd] * kn[w_col * DIM + w_kd];
                }
                aa[w_row * CHUNK + w_col] = (gg[w_row] - gg[w_col]).exp() * wdot;
            }
            w_at += 256usize;
        }
        if t < c {
            wj[t] = (gg[c - 1usize] - gg[t]).exp();
        }
        sync_cube();

        let mut y_at = t;
        while y_at < c * COLS {
            let y_row = y_at / COLS;
            let y_d2 = y_at % COLS;
            let y_col = d0 + y_d2;
            let mut yacc = 0.0f32;
            for prev in 0..y_row + 1usize {
                yacc += aa[y_row * CHUNK + prev] * dl[prev * COLS + y_d2];
            }
            let yob = (base + y_row) * n_v * DIM + h * DIM + y_col;
            out[yob] += yacc;
            y_at += 256usize;
        }

        let egl = gg[c - 1usize].exp();
        let mut s_at = t;
        while s_at < DIM * COLS {
            let s_kd = s_at / COLS;
            let s_d2 = s_at % COLS;
            let s_col = d0 + s_d2;
            let mut sacc = egl * state[sbase + s_kd * DIM + s_col];
            for step in 0..c {
                sacc += wj[step] * kn[step * DIM + s_kd] * dl[step * COLS + s_d2];
            }
            state[sbase + s_kd * DIM + s_col] = sacc;
            s_at += 256usize;
        }
        sync_cube();
    }
}

/// RMSNorm, per-channel weight, and SiLU of the output gate. In place on `y`.
#[cube(launch)]
fn gdn_out_norm(y: &mut [f32], z: &[f32], norm_w: &[f32], count: usize, n_v: usize, eps: f32) {
    let pair = CUBE_POS_X as usize;
    let token = pair / n_v;
    let hv = pair % n_v;
    let d = UNIT_POS_X as usize;
    let mut red = Shared::<[f32]>::new_slice(DIM);
    let live = token < count;
    if live {
        let idx = token * n_v * DIM + hv * DIM + d;
        let v = y[idx];
        red[d] = v * v;
    }
    sync_cube();
    if live && d == 0usize {
        let mut sum = 0.0f32;
        for i in 0..DIM {
            sum += red[i];
        }
        red[0] = 1.0f32 / f32::sqrt(sum / f32::cast_from(DIM) + eps);
    }
    sync_cube();
    if live {
        let idx = token * n_v * DIM + hv * DIM + d;
        let v = y[idx];
        let g = z[idx];
        y[idx] = v * red[0] * norm_w[d] * silu(g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::Ops;
    use crate::probe_client;

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn read(client: &cubecl_runtime::client::Client, h: Handle) -> Vec<f32> {
        let b = client.read_one(h).expect("read");
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn wave(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * seed).sin() * 0.25).collect()
    }

    /// `n_k == n_v`, or `n_v == 2 * n_k` with `n_k == 16`, so the serial
    /// kernel's hardcoded 16-key-head pairing applies.
    fn check(n_v: usize, n_k: usize, count: usize, start: usize) {
        let key_dim = n_k * DIM;
        let value_dim = n_v * DIM;
        let channels = key_dim * 2 + value_dim;
        let client = probe_client();
        let qkv = wave(count * channels, 0.017);
        let z = wave(count * value_dim, 0.013);
        let beta = wave(count * n_v, 0.07);
        let alpha = wave(count * n_v, 0.05);
        let mut a = wave(n_v, 0.2);
        for x in &mut a {
            *x = -x.abs() - 0.1;
        }
        let dt = wave(n_v, 0.03);
        let wconv = wave(channels * 4, 0.11);
        let norm_w = wave(DIM, 0.09);
        let state0 = wave(n_v * DIM * DIM, 0.004);
        let ring0 = wave(4 * channels, 0.02);
        let eps = 1.0e-6;
        let qscale = 1.0 / (DIM as f32).sqrt();

        let run = |chunked: bool| {
            let qkv_h = client.create_from_slice(&bytes(&qkv));
            let z_h = client.create_from_slice(&bytes(&z));
            let beta_h = client.create_from_slice(&bytes(&beta));
            let alpha_h = client.create_from_slice(&bytes(&alpha));
            let a_h = client.create_from_slice(&bytes(&a));
            let dt_h = client.create_from_slice(&bytes(&dt));
            let w_h = client.create_from_slice(&bytes(&wconv));
            let n_h = client.create_from_slice(&bytes(&norm_w));
            let state = client.create_from_slice(&bytes(&state0));
            let ring = client.create_from_slice(&bytes(&ring0));
            let out = client.empty(count * value_dim * 4);
            let t0 = std::time::Instant::now();
            if chunked {
                prefill(
                    &client, &qkv_h, &z_h, &beta_h, &alpha_h, &ring, &w_h, &dt_h, &a_h, &state,
                    &n_h, &out, start, count, channels, key_dim, n_v, eps, qscale,
                );
            } else {
                Ops::gdn_chunk_serial(
                    &client, &qkv_h, &z_h, &beta_h, &alpha_h, &ring, &w_h, &dt_h, &a_h, &state,
                    &n_h, &out, start, count, channels, key_dim, n_v, eps, qscale,
                );
            }
            let out_v = read(&client, out);
            let ms = t0.elapsed().as_secs_f64() * 1.0e3;
            let state_v = read(&client, state);
            let ring_v = read(&client, ring);
            (out_v, state_v, ring_v, ms)
        };

        let (out_s, state_s, ring_s, ms_s) = run(false);
        let (out_c, state_c, ring_c, ms_c) = run(true);
        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let out_d = diff(&out_s, &out_c);
        let state_d = diff(&state_s, &state_c);
        let ring_d = diff(&ring_s, &ring_c);
        let mag = out_s
            .iter()
            .chain(&state_s)
            .map(|v| v.abs())
            .fold(1.0f32, f32::max);
        eprintln!(
            "gdn n_v={n_v} count={count} serial {ms_s:.2} ms chunked {ms_c:.2} ms out {out_d:.3e} state {state_d:.3e} ring {ring_d:.3e} mag {mag:.3e}"
        );
        assert!(ring_d == 0.0, "conv ring diverged by {ring_d}");
        assert!(
            out_d <= mag * 1.0e-3 && state_d <= mag * 1.0e-3,
            "chunked solve diverged out {out_d} state {state_d} mag {mag}"
        );
    }

    #[test]
    #[ignore]
    fn gdn_chunked_matches_serial() {
        check(4, 4, 1, 0);
        check(4, 4, 40, 5);
        check(32, 16, 256, 0);
    }
}
