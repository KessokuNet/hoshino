//! Benchmarks the all-experts EQ1 grouped prefill GEMM.

use hoshino_kernels::backend;
use std::time::Instant;

fn run(name: &str, out_dim: usize, in_dim: usize, by_pair: u32) {
    let device = backend::vulkan_device();
    let n_expert = 256usize;
    let n = 251usize;
    let n_used = 8usize;
    let m_pairs = n * n_used;
    let block = 35usize;
    let nblocks = in_dim / 256usize;
    let slice_bytes = out_dim * nblocks * block;
    let mut w = vec![0u8; (slice_bytes * n_expert + 4).div_ceil(4) * 4];
    for b in w.chunks_exact_mut(block) {
        for (i, v) in b.iter_mut().enumerate() {
            *v = ((i * 19 + 7) & 0xff) as u8;
        }
        b[0] = 0x38;
    }
    let scales: Vec<f32> = (0..n_expert * out_dim)
        .map(|i| 0.5 + 0.001 * (i % 97) as f32)
        .collect();
    // Pair p picks token p/8 and expert ((p/8)*8 + p%8) % 256.
    let token_expert = |p: usize| -> usize { ((p / n_used) * n_used + p % n_used) % n_expert };
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n_expert];
    for p in 0..m_pairs {
        buckets[token_expert(p)].push(p as u32);
    }
    let mut starts = vec![0u32; n_expert + 1];
    let mut pairs = Vec::with_capacity(m_pairs);
    for e in 0..n_expert {
        starts[e] = pairs.len() as u32;
        pairs.extend_from_slice(&buckets[e]);
    }
    starts[n_expert] = pairs.len() as u32;

    let wt = backend::upload_bytes(&device, &w);
    let st = backend::upload_f32(&device, &scales);
    let pt = backend::upload_u32(&device, &pairs);
    let stt = backend::upload_u32(&device, &starts);
    let x_rows = if by_pair == 0 { n } else { m_pairs };
    let x: Vec<f32> = (0..x_rows * in_dim)
        .map(|i| ((i % 83) as f32) * 0.01 - 0.4)
        .collect();
    let xt = backend::upload_f32(&device, &x);
    let out = backend::alloc_f32(&device, m_pairs * out_dim);

    for it in 0..5 {
        let out = backend::matmul_eq1_grouped_all(
            wt.clone(),
            st.clone(),
            xt.clone(),
            pt.clone(),
            stt.clone(),
            out.clone(),
            out_dim,
            in_dim,
            n_expert,
            slice_bytes,
            0,
            m_pairs,
            by_pair,
            n_used,
        );
        let t = Instant::now();
        let _ = backend::read_f32(&out, 1).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if it > 0 {
            let flops = 2.0 * m_pairs as f64 * out_dim as f64 * in_dim as f64;
            println!(
                "{name} run {it}: {ms:.2} ms, {:.1} GFLOPS",
                flops / (ms * 1e6)
            );
        }
    }
}

fn main() {
    run("gate 512x2048 n251", 512, 2048, 0);
    run("down 2048x512 n251", 2048, 512, 1);
}
