//! Throughput of the host IQ3_S expert matmul at a real expert shape.
//!
//! ```text
//! cargo run --release -p hoshino-num --example iq3s_cpu_bench
//! ```

use hoshino_num::blocks::iq3s_cpu::{IQ3S_BLOCK_BYTES, matmul_iq3s_q8, quantize_q8};
use std::time::Instant;

fn main() {
    let out_dim = 512usize;
    let in_dim = 2048usize;
    let tokens: usize = std::env::var("TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(241);
    let blocks = in_dim / 256;

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut w = vec![0u8; out_dim * blocks * IQ3S_BLOCK_BYTES];
    for chunk in w.chunks_mut(IQ3S_BLOCK_BYTES) {
        for byte in chunk.iter_mut() {
            *byte = next() as u8;
        }
        let d = hoshino_num::f32_to_f16(0.25).to_le_bytes();
        chunk[0] = d[0];
        chunk[1] = d[1];
    }
    let mut x = vec![0f32; tokens * in_dim];
    for v in x.iter_mut() {
        *v = (next() % 2001) as f32 / 1000.0 - 1.0;
    }
    let mut xq = vec![0i8; x.len()];
    let mut xd = vec![0f32; tokens * blocks * 8];
    quantize_q8(&x, &mut xq, &mut xd);
    let mut out = vec![0f32; tokens * out_dim];

    let flops = 2.0 * (out_dim * in_dim * tokens) as f64;
    let bytes = (w.len() + x.len() * 4) as f64;
    let reps = 5;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        matmul_iq3s_q8(&w, &xq, &xd, &mut out, out_dim, in_dim, tokens).expect("matmul");
        best = best.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "iq3s cpu: {out_dim}x{in_dim} x {tokens} tokens  {:.1} ms  {:.1} GFLOP/s  {:.2} GB/s of weights",
        best * 1e3,
        flops / best / 1e9,
        w.len() as f64 / best / 1e9,
    );
    println!("  (one expert per call; the layer loop parallelises across experts)");
    let _ = bytes;

    // Aggregate: six experts at once, which is what a layer actually does.
    use rayon::prelude::*;
    let experts = 6usize;
    let t0 = Instant::now();
    (0..experts).into_par_iter().for_each(|_| {
        let mut local = vec![0f32; tokens * out_dim];
        matmul_iq3s_q8(&w, &xq, &xd, &mut local, out_dim, in_dim, tokens).expect("matmul");
    });
    let agg = t0.elapsed().as_secs_f64();
    println!(
        "  {experts} experts in parallel: {:.1} ms  {:.1} GB/s of weights",
        agg * 1e3,
        (experts * w.len()) as f64 / agg / 1e9,
    );
}
