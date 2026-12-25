//! Prefill attention: one cubek launch of the last `q` queries versus the
//! handrolled scores/softmax/output trio run once per query.
//!
//! Qwen3.5-4B geometry (16/4/256). `q` is the 256-token prefill grid, or the
//! whole cache when it is shorter.
//! `cargo run --release -p hoshino-kernels --example attnbench`
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_kernels::attention::{DecodeScratch, decode_attention, prefill_attention};
use hoshino_kernels::ops::Ops;
use hoshino_kernels::probe_client;
use std::time::Instant;

const N_HEADS: usize = 16;
const N_KV: usize = 4;
const HEAD_DIM: usize = 256;
const ROW: usize = N_HEADS * HEAD_DIM;
const FULL_LAYERS: usize = 8;
const CTX: usize = 1024;
const SEQS: [usize; 4] = [64, 256, 512, 1024];

fn main() {
    let c = probe_client();
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let q_cap = 256;
    let q = fill(&c, q_cap * ROW);
    let k = fill(&c, CTX * N_KV * HEAD_DIM);
    let v = fill(&c, CTX * N_KV * HEAD_DIM);
    let out = c.empty(q_cap * ROW * 4);
    let one_q = c.empty(ROW * 4);
    let scores = c.empty(N_HEADS * CTX * 4);
    let hand = c.empty(ROW * 4);
    let mut scratch = DecodeScratch::new();

    // Size the workspace at the longest problem so the sweep times reuse.
    prefill_attention(
        &c,
        &q,
        &k,
        &v,
        &out,
        N_HEADS,
        N_KV,
        HEAD_DIM,
        q_cap,
        CTX,
        scale,
        &mut scratch,
    )
    .expect("warmup");
    let _ = c.read_one(out.clone());

    decode_sweep(&c, &q, &hand, &mut scratch, scale);

    for &seq in &SEQS {
        let queries = seq.min(q_cap);
        let max_abs = parity(
            &c,
            &q,
            &k,
            &v,
            &out,
            &one_q,
            &scores,
            &hand,
            &mut scratch,
            seq,
            queries,
            scale,
        );
        let cubek = time(&c, &out, || {
            prefill_attention(
                &c,
                &q,
                &k,
                &v,
                &out,
                N_HEADS,
                N_KV,
                HEAD_DIM,
                queries,
                seq,
                scale,
                &mut scratch,
            )
            .expect("cubek");
        });
        let handrolled = time(&c, &hand, || {
            for t in 0..queries {
                let n = seq - queries + t + 1;
                Ops::attn_scores(
                    &c, &one_q, &k, &scores, N_HEADS, N_KV, HEAD_DIM, n, CTX, scale, 0,
                );
                Ops::attn_softmax(&c, &scores, N_HEADS, n, CTX, 0);
                Ops::attn_output(&c, &scores, &v, &hand, N_HEADS, N_KV, HEAD_DIM, n, CTX, 0);
            }
        });
        let wins = cubek < handrolled;
        println!(
            "{{\"seq\":{seq},\"queries\":{queries},\"handrolled_ms\":{handrolled:.3},\"cubek_ms\":{cubek:.3},\"layers8_handrolled_ms\":{:.3},\"layers8_cubek_ms\":{:.3},\"max_abs\":{max_abs:.4e},\"cubek_wins\":{wins}}}",
            handrolled * FULL_LAYERS as f64,
            cubek * FULL_LAYERS as f64,
        );
    }
}

/// Qwen3.5 decode is one query against the whole cache. Compare the
/// handrolled scores/softmax/output trio with the cubek decode launch.
fn decode_sweep(c: &Client, q: &Handle, hand: &Handle, scratch: &mut DecodeScratch, scale: f32) {
    let seqs = [8usize, 32, 128, 256, 512, 1024, 2048, 4096, 8192];
    // The sweep needs caches past the prefill one's 1024 positions, and a
    // score buffer for the longest cache.
    let stride = *seqs.last().expect("nonempty sweep");
    let k = fill(c, stride * N_KV * HEAD_DIM);
    let v = fill(c, stride * N_KV * HEAD_DIM);
    let cubed = c.empty(ROW * 4);
    let q_one = c.empty(ROW * 4);
    Ops::copy_f32(c, q, 0, &q_one, 0, ROW);
    let scores = c.empty(N_HEADS * stride * 4);
    for &seq in &seqs {
        let handrolled = time(c, hand, || {
            Ops::attn_scores(
                c, &q_one, &k, &scores, N_HEADS, N_KV, HEAD_DIM, seq, stride, scale, 0,
            );
            Ops::attn_softmax(c, &scores, N_HEADS, seq, stride, 0);
            Ops::attn_output(
                c, &scores, &v, hand, N_HEADS, N_KV, HEAD_DIM, seq, stride, 0,
            );
        });
        let cubed_ms = time(c, &cubed, || {
            decode_attention(
                c, &q_one, &k, &v, &cubed, N_HEADS, N_KV, HEAD_DIM, seq, scale, scratch,
            )
            .expect("cubek decode");
        });
        Ops::attn_scores(
            c, &q_one, &k, &scores, N_HEADS, N_KV, HEAD_DIM, seq, stride, scale, 0,
        );
        Ops::attn_softmax(c, &scores, N_HEADS, seq, stride, 0);
        Ops::attn_output(
            c, &scores, &v, hand, N_HEADS, N_KV, HEAD_DIM, seq, stride, 0,
        );
        let hand_v = read_f32(c, hand, ROW);
        let cubed_v = read_f32(c, &cubed, ROW);
        let mut max_abs = 0.0f32;
        for (g, e) in cubed_v.iter().zip(&hand_v) {
            max_abs = max_abs.max((g - e).abs());
        }
        println!(
            "{{\"decode_seq\":{seq},\"handrolled_ms\":{handrolled:.3},\"cubek_ms\":{cubed_ms:.3},\"max_abs\":{max_abs:.4e},\"cubek_wins\":{}}}",
            cubed_ms < handrolled
        );
    }
}

fn fill(c: &Client, n: usize) -> Handle {
    let values: Vec<f32> = (0..n)
        .map(|i| ((i * 17) % 100) as f32 / 50.0 - 1.0)
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    c.create_from_slice(&bytes)
}

fn time(c: &Client, sync: &Handle, mut body: impl FnMut()) -> f64 {
    body();
    let _ = c.read_one(sync.clone());
    let n = 3;
    let t0 = Instant::now();
    for _ in 0..n {
        body();
    }
    let _ = c.read_one(sync.clone());
    t0.elapsed().as_secs_f64() * 1000.0 / n as f64
}

fn parity(
    c: &Client,
    q: &Handle,
    k: &Handle,
    v: &Handle,
    out: &Handle,
    one_q: &Handle,
    scores: &Handle,
    hand: &Handle,
    scratch: &mut DecodeScratch,
    seq: usize,
    queries: usize,
    scale: f32,
) -> f32 {
    prefill_attention(
        c, q, k, v, out, N_HEADS, N_KV, HEAD_DIM, queries, seq, scale, scratch,
    )
    .expect("parity cubek");
    let cubed = read_f32(c, out, queries * ROW);
    let mut max_abs = 0.0f32;
    // The diagonal's ends: the oldest query in the chunk and the newest.
    for t in [0, queries - 1] {
        let n = seq - queries + t + 1;
        Ops::copy_f32(c, q, t * ROW, one_q, 0, ROW);
        Ops::attn_scores(
            c, one_q, k, scores, N_HEADS, N_KV, HEAD_DIM, n, CTX, scale, 0,
        );
        Ops::attn_softmax(c, scores, N_HEADS, n, CTX, 0);
        Ops::attn_output(c, scores, v, hand, N_HEADS, N_KV, HEAD_DIM, n, CTX, 0);
        let hand_v = read_f32(c, hand, ROW);
        for (g, e) in cubed[t * ROW..(t + 1) * ROW].iter().zip(&hand_v) {
            max_abs = max_abs.max((g - e).abs());
        }
    }
    max_abs
}

fn read_f32(c: &Client, handle: &Handle, n: usize) -> Vec<f32> {
    let bytes = c.read_one(handle.clone()).expect("read").to_vec();
    bytes
        .chunks_exact(4)
        .take(n)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}
