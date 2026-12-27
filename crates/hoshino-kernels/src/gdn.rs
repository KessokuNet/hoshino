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
    gate_sigmoid: u32,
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
        gate_sigmoid,
    );
}

#[cube]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

/// Sum of a `vec4`. The K reduction keeps four partials so the FMAs in one
/// step do not depend on each other.
#[cube]
fn hsum4(v: Vector<f32, Const<4>>) -> f32 {
    v.extract(0usize) + v.extract(1usize) + v.extract(2usize) + v.extract(3usize)
}

#[cube]
fn pack4(x0: f32, x1: f32, x2: f32, x3: f32) -> Vector<f32, Const<4>> {
    let mut packed = Vector::<f32, Const<4>>::broadcast(0.0f32);
    packed.insert(0usize, x0);
    packed.insert(1usize, x1);
    packed.insert(2usize, x2);
    packed.insert(3usize, x3);
    packed
}

#[cube]
fn zero4() -> Vector<f32, Const<4>> {
    Vector::<f32, Const<4>>::broadcast(0.0f32)
}

/// Raw sample `back` positions before `start`, or zero when that token was
/// never written. `back` is 1, 2 or 3.
#[cube]
fn ring_at(ring: &mut [f32], off: usize, channels: usize, start: usize, back: usize) -> f32 {
    if start >= back {
        ring[((start - back) & 3usize) * channels + off]
    } else {
        0.0f32
    }
}

/// Depthwise conv of width 4 and SiLU, one workgroup per value head. Q and K
/// are shared by a pair of value heads, so only the lower head writes them and
/// their ring slots.
///
/// The ring is a 4-deep history per channel. Reading it back from global memory
/// on every token made the 256-step loop wait on its own stores; the history
/// stays in registers and the ring is written once, after the chunk.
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
        let vw0 = wconv[v_off * 4usize];
        let vw1 = wconv[v_off * 4usize + 1usize];
        let vw2 = wconv[v_off * 4usize + 2usize];
        let vw3 = wconv[v_off * 4usize + 3usize];
        let mut vh1 = ring_at(ring, v_off, channels, start, 1usize);
        let mut vh2 = ring_at(ring, v_off, channels, start, 2usize);
        let mut vh3 = ring_at(ring, v_off, channels, start, 3usize);
        let mut vh4 = 0.0f32;
        let mut qh1 = 0.0f32;
        let mut qh2 = 0.0f32;
        let mut qh3 = 0.0f32;
        let mut qh4 = 0.0f32;
        let mut kh1 = 0.0f32;
        let mut kh2 = 0.0f32;
        let mut kh3 = 0.0f32;
        let mut kh4 = 0.0f32;
        let mut wq0 = 0.0f32;
        let mut wq1 = 0.0f32;
        let mut wq2 = 0.0f32;
        let mut wq3 = 0.0f32;
        let mut wk0 = 0.0f32;
        let mut wk1 = 0.0f32;
        let mut wk2 = 0.0f32;
        let mut wk3 = 0.0f32;
        if write_k {
            wq0 = wconv[q_off * 4usize];
            wq1 = wconv[q_off * 4usize + 1usize];
            wq2 = wconv[q_off * 4usize + 2usize];
            wq3 = wconv[q_off * 4usize + 3usize];
            wk0 = wconv[k_off * 4usize];
            wk1 = wconv[k_off * 4usize + 1usize];
            wk2 = wconv[k_off * 4usize + 2usize];
            wk3 = wconv[k_off * 4usize + 3usize];
            qh1 = ring_at(ring, q_off, channels, start, 1usize);
            qh2 = ring_at(ring, q_off, channels, start, 2usize);
            qh3 = ring_at(ring, q_off, channels, start, 3usize);
            kh1 = ring_at(ring, k_off, channels, start, 1usize);
            kh2 = ring_at(ring, k_off, channels, start, 2usize);
            kh3 = ring_at(ring, k_off, channels, start, 3usize);
        }
        for t in 0..count {
            let src = t * channels;
            let cv = qkv[src + v_off];
            let sv = vw3 * cv + vw2 * vh1 + vw1 * vh2 + vw0 * vh3;
            vh4 = vh3;
            vh3 = vh2;
            vh2 = vh1;
            vh1 = cv;
            v[t * n_v_heads * DIM + hv * DIM + d] = silu(sv);
            if write_k {
                let cq = qkv[src + q_off];
                let ck = qkv[src + k_off];
                let sq = wq3 * cq + wq2 * qh1 + wq1 * qh2 + wq0 * qh3;
                let sk = wk3 * ck + wk2 * kh1 + wk1 * kh2 + wk0 * kh3;
                qh4 = qh3;
                qh3 = qh2;
                qh2 = qh1;
                qh1 = cq;
                kh4 = kh3;
                kh3 = kh2;
                kh2 = kh1;
                kh1 = ck;
                q[t * key_dim + q_off] = silu(sq);
                k[t * key_dim + q_off] = silu(sk);
            }
        }
        let last = start + count - 1usize;
        if count >= 1usize {
            ring[(last & 3usize) * channels + v_off] = vh1;
        }
        if count >= 2usize {
            ring[((last - 1usize) & 3usize) * channels + v_off] = vh2;
        }
        if count >= 3usize {
            ring[((last - 2usize) & 3usize) * channels + v_off] = vh3;
        }
        if count >= 4usize {
            ring[((last - 3usize) & 3usize) * channels + v_off] = vh4;
        }
        if write_k {
            if count >= 1usize {
                let slot1 = (last & 3usize) * channels;
                ring[slot1 + q_off] = qh1;
                ring[slot1 + k_off] = kh1;
            }
            if count >= 2usize {
                let slot2 = ((last - 1usize) & 3usize) * channels;
                ring[slot2 + q_off] = qh2;
                ring[slot2 + k_off] = kh2;
            }
            if count >= 3usize {
                let slot3 = ((last - 2usize) & 3usize) * channels;
                ring[slot3 + q_off] = qh3;
                ring[slot3 + k_off] = kh3;
            }
            if count >= 4usize {
                let slot4 = ((last - 3usize) & 3usize) * channels;
                ring[slot4 + q_off] = qh4;
                ring[slot4 + k_off] = kh4;
            }
        }
    }
}

/// Stage one 16-wide K tile of normalized q and k. 128 vec4s, so the low
/// 128 lanes each write one. Raw global values are scaled here; the tile is
/// the only copy that later steps read.
#[cube]
fn load_kq_tile(
    k: &[Vector<f32, Const<4>>],
    q: &[Vector<f32, Const<4>>],
    kn: &mut Shared<[Vector<f32, Const<4>>]>,
    qn: &mut Shared<[Vector<f32, Const<4>>]>,
    knrm: &Shared<[f32]>,
    qnrm: &Shared<[f32]>,
    t: usize,
    base: usize,
    tile: usize,
    c: usize,
    n_k: usize,
    khid: usize,
) {
    if t < 128usize {
        let local = t / CHUNK;
        let tok = t % CHUNK;
        let dst = local * CHUNK + tok;
        if tok < c {
            let src = ((base + tok) * n_k + khid) * 32usize + tile * 4usize + local;
            kn[dst] = fma(
                k[src],
                Vector::<f32, Const<4>>::broadcast(knrm[tok]),
                zero4(),
            );
            qn[dst] = fma(
                q[src],
                Vector::<f32, Const<4>>::broadcast(qnrm[tok]),
                zero4(),
            );
        } else {
            kn[dst] = zero4();
            qn[dst] = zero4();
        }
    }
}

/// One workgroup owns one value head and 32 state columns, and walks the chunk
/// in blocks of 32 tokens. Columns of Δ are independent, so the `[32, 32]`
/// products are repeated per column block.
///
/// K is staged 16 elements at a time, and the same slice of the state tile
/// is staged with it. A full chunk of q and k plus the Gram scratch is one
/// workgroup on a 64KB GCN CU, which leaves every load exposed; unrolling
/// that loop also blew past the instruction cache. Each thread owns one
/// column and four token rows and keeps the dot as four partials. Bindings
/// are not shadowed: cubecl merges them.
#[cube(launch)]
fn gdn_solve(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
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
    let d2 = t % COLS;
    let jb = t / COLS;
    let col = d0 + d2;
    let row0 = jb;
    let row1 = jb + 8usize;
    let row2 = jb + 16usize;
    let row3 = jb + 24usize;

    // 4 K-groups × 32 tokens. A group is four consecutive K.
    let mut kn = Shared::<[Vector<f32, Const<4>>]>::new_slice(4usize * CHUNK);
    let mut qn = Shared::<[Vector<f32, Const<4>>]>::new_slice(4usize * CHUNK);
    let mut aa = Shared::<[f32]>::new_slice(CHUNK * CHUNK);
    let mut dl = Shared::<[f32]>::new_slice(CHUNK * COLS);
    let mut gg = Shared::<[f32]>::new_slice(CHUNK);
    let mut bb = Shared::<[f32]>::new_slice(CHUNK);
    let mut gt = Shared::<[f32]>::new_slice(CHUNK);
    let mut wj = Shared::<[f32]>::new_slice(CHUNK);
    let mut knrm = Shared::<[f32]>::new_slice(CHUNK);
    let mut qnrm = Shared::<[f32]>::new_slice(CHUNK);
    let mut red = Shared::<[f32]>::new_slice(256usize);
    // 16 K × 32 columns. Strided global loads of this slice were the latency
    // the waves could not cover; once staged, a column is four shared reads.
    let mut st = Shared::<[f32]>::new_slice(16usize * COLS);

    let nchunk = (rows + CHUNK - 1usize) / CHUNK;
    for chunk in 0..nchunk {
        let base = chunk * CHUNK;
        let c = if base + CHUNK <= rows {
            CHUNK
        } else {
            rows - base
        };

        let ntok = t / 8usize;
        let nlane = t % 8usize;
        let mut ksq = 0.0f32;
        let mut qsq = 0.0f32;
        if ntok < c {
            #[unroll]
            for part in 0..4usize {
                let gk4 = nlane + part * 8usize;
                let srcn = ((base + ntok) * n_k + khid) * 32usize + gk4;
                let kvn = k[srcn];
                let qvn = q[srcn];
                ksq += hsum4(fma(kvn, kvn, zero4()));
                qsq += hsum4(fma(qvn, qvn, zero4()));
            }
        }
        red[t] = ksq;
        sync_cube();
        if nlane == 0usize && ntok < c {
            let mut ksum = 0.0f32;
            #[unroll]
            for kslot in 0..8usize {
                ksum += red[ntok * 8usize + kslot];
            }
            knrm[ntok] = 1.0f32 / f32::sqrt(ksum + eps);
        }
        sync_cube();
        red[t] = qsq;
        sync_cube();
        if nlane == 0usize && ntok < c {
            let mut qsum = 0.0f32;
            #[unroll]
            for qslot in 0..8usize {
                qsum += red[ntok * 8usize + qslot];
            }
            qnrm[ntok] = qscale / f32::sqrt(qsum + eps);
        }
        sync_cube();

        if t < c {
            let ga = (base + t) * n_v + h;
            let beta = beta_in[ga];
            bb[t] = 1.0f32 / (1.0f32 + (-beta).exp());
            let alpha = alpha_in[ga] + dt_bias[h];
            let soft = if alpha > 0.0f32 {
                alpha + (1.0f32 + (-alpha).exp()).ln()
            } else {
                (1.0f32 + alpha.exp()).ln()
            };
            gt[t] = a[h] * soft;
        }
        sync_cube();
        if t == 0usize {
            let mut grun = 0.0f32;
            for gstep in 0..c {
                grun += gt[gstep];
                gg[gstep] = grun;
            }
        }
        sync_cube();

        // One pass owns every dot. Splitting the rows into extra K sweeps
        // quadrupled occupancy and then spent it on the repeated loads.
        let mut rk0 = zero4();
        let mut rq0 = zero4();
        let mut ak0 = zero4();
        let mut wk0 = zero4();
        let mut rk1 = zero4();
        let mut rq1 = zero4();
        let mut ak1 = zero4();
        let mut wk1 = zero4();
        let mut rk2 = zero4();
        let mut rq2 = zero4();
        let mut ak2 = zero4();
        let mut wk2 = zero4();
        let mut rk3 = zero4();
        let mut rq3 = zero4();
        let mut ak3 = zero4();
        let mut wk3 = zero4();
        // Runtime trip count: a literal `0..8` is unrolled into a shader
        // larger than the instruction cache, and the extra fetches ate the
        // occupancy win.
        if t == 0usize {
            red[0] = 8.0f32;
        }
        sync_cube();
        let ntiles = usize::cast_from(red[0]);
        for tile in 0..ntiles {
            load_kq_tile(
                k, q, &mut kn, &mut qn, &knrm, &qnrm, t, base, tile, c, n_k, khid,
            );
            let se0 = t;
            let se1 = t + 256usize;
            let sk0 = se0 / COLS;
            let sc0 = se0 % COLS;
            let sk1 = se1 / COLS;
            let sc1 = se1 % COLS;
            st[sk0 * COLS + sc0] = state[sbase + (tile * 16usize + sk0) * DIM + d0 + sc0];
            st[sk1 * COLS + sc1] = state[sbase + (tile * 16usize + sk1) * DIM + d0 + sc1];
            sync_cube();
            #[unroll]
            for local in 0..4usize {
                let sv = pack4(
                    st[(local * 4usize) * COLS + d2],
                    st[(local * 4usize + 1usize) * COLS + d2],
                    st[(local * 4usize + 2usize) * COLS + d2],
                    st[(local * 4usize + 3usize) * COLS + d2],
                );
                let kb = kn[local * CHUNK + d2];
                let kv0 = kn[local * CHUNK + row0];
                let qv0 = qn[local * CHUNK + row0];
                rk0 = fma(kv0, sv, rk0);
                rq0 = fma(qv0, sv, rq0);
                ak0 = fma(kv0, kb, ak0);
                wk0 = fma(qv0, kb, wk0);
                let kv1 = kn[local * CHUNK + row1];
                let qv1 = qn[local * CHUNK + row1];
                rk1 = fma(kv1, sv, rk1);
                rq1 = fma(qv1, sv, rq1);
                ak1 = fma(kv1, kb, ak1);
                wk1 = fma(qv1, kb, wk1);
                let kv2 = kn[local * CHUNK + row2];
                let qv2 = qn[local * CHUNK + row2];
                rk2 = fma(kv2, sv, rk2);
                rq2 = fma(qv2, sv, rq2);
                ak2 = fma(kv2, kb, ak2);
                wk2 = fma(qv2, kb, wk2);
                let kv3 = kn[local * CHUNK + row3];
                let qv3 = qn[local * CHUNK + row3];
                rk3 = fma(kv3, sv, rk3);
                rq3 = fma(qv3, sv, rq3);
                ak3 = fma(kv3, kb, ak3);
                wk3 = fma(qv3, kb, wk3);
            }
            sync_cube();
        }
        if row0 < c {
            let eg0 = gg[row0].exp();
            let ob0 = (base + row0) * n_v * DIM + h * DIM + col;
            dl[row0 * COLS + d2] = bb[row0] * (v[ob0] - eg0 * hsum4(rk0));
            out[ob0] = eg0 * hsum4(rq0);
            if d2 < row0 {
                aa[row0 * CHUNK + d2] = bb[row0] * (gg[row0] - gg[d2]).exp() * hsum4(ak0);
            }
        } else {
            dl[row0 * COLS + d2] = 0.0f32;
        }
        if row1 < c {
            let eg1 = gg[row1].exp();
            let ob1 = (base + row1) * n_v * DIM + h * DIM + col;
            dl[row1 * COLS + d2] = bb[row1] * (v[ob1] - eg1 * hsum4(rk1));
            out[ob1] = eg1 * hsum4(rq1);
            if d2 < row1 {
                aa[row1 * CHUNK + d2] = bb[row1] * (gg[row1] - gg[d2]).exp() * hsum4(ak1);
            }
        } else {
            dl[row1 * COLS + d2] = 0.0f32;
        }
        if row2 < c {
            let eg2 = gg[row2].exp();
            let ob2 = (base + row2) * n_v * DIM + h * DIM + col;
            dl[row2 * COLS + d2] = bb[row2] * (v[ob2] - eg2 * hsum4(rk2));
            out[ob2] = eg2 * hsum4(rq2);
            if d2 < row2 {
                aa[row2 * CHUNK + d2] = bb[row2] * (gg[row2] - gg[d2]).exp() * hsum4(ak2);
            }
        } else {
            dl[row2 * COLS + d2] = 0.0f32;
        }
        if row3 < c {
            let eg3 = gg[row3].exp();
            let ob3 = (base + row3) * n_v * DIM + h * DIM + col;
            dl[row3 * COLS + d2] = bb[row3] * (v[ob3] - eg3 * hsum4(rk3));
            out[ob3] = eg3 * hsum4(rq3);
            if d2 < row3 {
                aa[row3 * CHUNK + d2] = bb[row3] * (gg[row3] - gg[d2]).exp() * hsum4(ak3);
            }
        } else {
            dl[row3 * COLS + d2] = 0.0f32;
        }
        sync_cube();

        for solve_row in 1..c {
            if t < COLS {
                let mut solve_acc = dl[solve_row * COLS + t];
                for solve_prev in 0..solve_row {
                    solve_acc -= aa[solve_row * CHUNK + solve_prev] * dl[solve_prev * COLS + t];
                }
                dl[solve_row * COLS + t] = solve_acc;
            }
            sync_cube();
        }

        if t < CHUNK {
            if t < c {
                wj[t] = (gg[c - 1usize] - gg[t]).exp();
            } else {
                wj[t] = 0.0f32;
            }
        }
        if row0 < c && d2 <= row0 {
            aa[row0 * CHUNK + d2] = (gg[row0] - gg[d2]).exp() * hsum4(wk0);
        }
        if row1 < c && d2 <= row1 {
            aa[row1 * CHUNK + d2] = (gg[row1] - gg[d2]).exp() * hsum4(wk1);
        }
        if row2 < c && d2 <= row2 {
            aa[row2 * CHUNK + d2] = (gg[row2] - gg[d2]).exp() * hsum4(wk2);
        }
        if row3 < c && d2 <= row3 {
            aa[row3 * CHUNK + d2] = (gg[row3] - gg[d2]).exp() * hsum4(wk3);
        }
        sync_cube();

        if row0 < c {
            let mut yacc0 = 0.0f32;
            for yj0 in 0..row0 + 1usize {
                yacc0 += aa[row0 * CHUNK + yj0] * dl[yj0 * COLS + d2];
            }
            out[(base + row0) * n_v * DIM + h * DIM + col] += yacc0;
        }
        if row1 < c {
            let mut yacc1 = 0.0f32;
            for yj1 in 0..row1 + 1usize {
                yacc1 += aa[row1 * CHUNK + yj1] * dl[yj1 * COLS + d2];
            }
            out[(base + row1) * n_v * DIM + h * DIM + col] += yacc1;
        }
        if row2 < c {
            let mut yacc2 = 0.0f32;
            for yj2 in 0..row2 + 1usize {
                yacc2 += aa[row2 * CHUNK + yj2] * dl[yj2 * COLS + d2];
            }
            out[(base + row2) * n_v * DIM + h * DIM + col] += yacc2;
        }
        if row3 < c {
            let mut yacc3 = 0.0f32;
            for yj3 in 0..row3 + 1usize {
                yacc3 += aa[row3 * CHUNK + yj3] * dl[yj3 * COLS + d2];
            }
            out[(base + row3) * n_v * DIM + h * DIM + col] += yacc3;
        }

        let egl = gg[c - 1usize].exp();
        let k4a = jb;
        let k4b = jb + 8usize;
        let k4c = jb + 16usize;
        let k4d = jb + 24usize;
        let mut su_a = pack4(
            state[sbase + (k4a * 4usize) * DIM + col] * egl,
            state[sbase + (k4a * 4usize + 1usize) * DIM + col] * egl,
            state[sbase + (k4a * 4usize + 2usize) * DIM + col] * egl,
            state[sbase + (k4a * 4usize + 3usize) * DIM + col] * egl,
        );
        let mut su_b = pack4(
            state[sbase + (k4b * 4usize) * DIM + col] * egl,
            state[sbase + (k4b * 4usize + 1usize) * DIM + col] * egl,
            state[sbase + (k4b * 4usize + 2usize) * DIM + col] * egl,
            state[sbase + (k4b * 4usize + 3usize) * DIM + col] * egl,
        );
        let mut su_c = pack4(
            state[sbase + (k4c * 4usize) * DIM + col] * egl,
            state[sbase + (k4c * 4usize + 1usize) * DIM + col] * egl,
            state[sbase + (k4c * 4usize + 2usize) * DIM + col] * egl,
            state[sbase + (k4c * 4usize + 3usize) * DIM + col] * egl,
        );
        let mut su_d = pack4(
            state[sbase + (k4d * 4usize) * DIM + col] * egl,
            state[sbase + (k4d * 4usize + 1usize) * DIM + col] * egl,
            state[sbase + (k4d * 4usize + 2usize) * DIM + col] * egl,
            state[sbase + (k4d * 4usize + 3usize) * DIM + col] * egl,
        );
        for stile in 0..ntiles {
            load_kq_tile(
                k, q, &mut kn, &mut qn, &knrm, &qnrm, t, base, stile, c, n_k, khid,
            );
            sync_cube();
            for slocal in 0..4usize {
                let sgk = stile * 4usize + slocal;
                if sgk == k4a {
                    for sja in 0..c {
                        let scale_a =
                            Vector::<f32, Const<4>>::broadcast(wj[sja] * dl[sja * COLS + d2]);
                        su_a = fma(kn[slocal * CHUNK + sja], scale_a, su_a);
                    }
                } else if sgk == k4b {
                    for sjb in 0..c {
                        let scale_b =
                            Vector::<f32, Const<4>>::broadcast(wj[sjb] * dl[sjb * COLS + d2]);
                        su_b = fma(kn[slocal * CHUNK + sjb], scale_b, su_b);
                    }
                } else if sgk == k4c {
                    for sjc in 0..c {
                        let scale_c =
                            Vector::<f32, Const<4>>::broadcast(wj[sjc] * dl[sjc * COLS + d2]);
                        su_c = fma(kn[slocal * CHUNK + sjc], scale_c, su_c);
                    }
                } else if sgk == k4d {
                    for sjd in 0..c {
                        let scale_d =
                            Vector::<f32, Const<4>>::broadcast(wj[sjd] * dl[sjd * COLS + d2]);
                        su_d = fma(kn[slocal * CHUNK + sjd], scale_d, su_d);
                    }
                }
            }
            sync_cube();
        }
        state[sbase + (k4a * 4usize) * DIM + col] = su_a.extract(0usize);
        state[sbase + (k4a * 4usize + 1usize) * DIM + col] = su_a.extract(1usize);
        state[sbase + (k4a * 4usize + 2usize) * DIM + col] = su_a.extract(2usize);
        state[sbase + (k4a * 4usize + 3usize) * DIM + col] = su_a.extract(3usize);
        state[sbase + (k4b * 4usize) * DIM + col] = su_b.extract(0usize);
        state[sbase + (k4b * 4usize + 1usize) * DIM + col] = su_b.extract(1usize);
        state[sbase + (k4b * 4usize + 2usize) * DIM + col] = su_b.extract(2usize);
        state[sbase + (k4b * 4usize + 3usize) * DIM + col] = su_b.extract(3usize);
        state[sbase + (k4c * 4usize) * DIM + col] = su_c.extract(0usize);
        state[sbase + (k4c * 4usize + 1usize) * DIM + col] = su_c.extract(1usize);
        state[sbase + (k4c * 4usize + 2usize) * DIM + col] = su_c.extract(2usize);
        state[sbase + (k4c * 4usize + 3usize) * DIM + col] = su_c.extract(3usize);
        state[sbase + (k4d * 4usize) * DIM + col] = su_d.extract(0usize);
        state[sbase + (k4d * 4usize + 1usize) * DIM + col] = su_d.extract(1usize);
        state[sbase + (k4d * 4usize + 2usize) * DIM + col] = su_d.extract(2usize);
        state[sbase + (k4d * 4usize + 3usize) * DIM + col] = su_d.extract(3usize);
        sync_cube();
    }
}

/// RMSNorm, per-channel weight, and the output gate. In place on `y`.
///
/// `gate_sigmoid == 0` is SiLU, which qwen35 uses. Anything else is the
/// sigmoid qwen4exp uses. They are not a rescale of each other.
#[cube(launch)]
fn gdn_out_norm(
    y: &mut [f32],
    z: &[f32],
    norm_w: &[f32],
    count: usize,
    n_v: usize,
    eps: f32,
    gate_sigmoid: u32,
) {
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
        let e = 1.0f32 + (-g).exp();
        let gate = if gate_sigmoid == 0u32 {
            g / e
        } else {
            1.0f32 / e
        };
        y[idx] = v * red[0] * norm_w[d] * gate;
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
    fn check(n_v: usize, n_k: usize, count: usize, start: usize, gate_sigmoid: u32) {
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
                    &client,
                    &qkv_h,
                    &z_h,
                    &beta_h,
                    &alpha_h,
                    &ring,
                    &w_h,
                    &dt_h,
                    &a_h,
                    &state,
                    &n_h,
                    &out,
                    start,
                    count,
                    channels,
                    key_dim,
                    n_v,
                    eps,
                    qscale,
                    gate_sigmoid,
                );
            } else {
                Ops::gdn_chunk_serial(
                    &client,
                    &qkv_h,
                    &z_h,
                    &beta_h,
                    &alpha_h,
                    &ring,
                    &w_h,
                    &dt_h,
                    &a_h,
                    &state,
                    &n_h,
                    &out,
                    start,
                    count,
                    channels,
                    key_dim,
                    n_v,
                    eps,
                    qscale,
                    gate_sigmoid,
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
        check(4, 4, 1, 0, 0);
        check(4, 4, 8, 0, 1);
        check(4, 4, 40, 5, 0);
        check(32, 16, 256, 0, 0);
    }
}
