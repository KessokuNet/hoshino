//! Quick timing probe for the EQ1 prefill kernels at Qwen4 35B-A3B shapes.
use hoshino_kernels::backend;
use std::time::Instant;

fn main() {
    let device = backend::vulkan_device();
    let n_embd = 2048usize;
    let n_ff = 512usize;
    let block = 35usize; // EQ1

    // Router: f32 256 x 2048, m=251.
    let (router_out_dim, m) = (256usize, 251usize);
    let w = backend::upload_f32(&device, &vec![0.01f32; router_out_dim * n_embd]);
    let x = backend::upload_f32(&device, &vec![0.1f32; m * n_embd]);
    let out = backend::alloc_f32(&device, m * router_out_dim);
    for _ in 0..3 {
        backend::matmul_f32(w.clone(), x.clone(), out.clone(), router_out_dim, n_embd, m);
    }
    let _ = backend::read_f32(&out, m * router_out_dim).unwrap();
    let t = Instant::now();
    for _ in 0..5 {
        backend::matmul_f32(w.clone(), x.clone(), out.clone(), router_out_dim, n_embd, m);
    }
    let _ = backend::read_f32(&out, m * router_out_dim).unwrap();
    println!(
        "router matmul_f32 256x2048 m=251: {:.2} ms",
        t.elapsed().as_secs_f64() * 1000.0 / 5.0
    );

    for (label, out_dim, in_dim) in [
        ("dense qkv EQ4", 8192usize, 2048usize),
        ("dense ssm_out EQ4", 2048usize, 4096usize),
        ("dense hc_up EQ4", 8192usize, 256usize),
        ("dense hc_down EQ4", 256usize, 8192usize),
    ] {
        let block = 134usize;
        let row_bytes = in_dim / 256 * block;
        let mut bytes = vec![0u8; out_dim * row_bytes + 4];
        let s = hoshino_num::f32_to_f16(0.5).to_le_bytes();
        for r in 0..out_dim {
            for b in 0..in_dim / 256 {
                let off = r * row_bytes + b * block;
                bytes[off..off + 2].copy_from_slice(&s);
            }
        }
        let w = backend::upload_bytes(&device, &bytes);
        let scale = backend::upload_f32(&device, &vec![0.5f32; out_dim + 4]);
        let x = backend::upload_f32(&device, &vec![0.1f32; m * in_dim]);
        let y = backend::alloc_f32(&device, m * in_dim);
        let ys = backend::alloc_f32(&device, m * in_dim / 32);
        let (y, ys) = backend::quantize_q8(x.clone(), y, ys, m * in_dim);
        let out = backend::alloc_f32(&device, m * out_dim);
        for _ in 0..2 {
            backend::matmul_scaled(
                hoshino_num::ggml::EQ4,
                w.clone(),
                scale.clone(),
                out_dim,
                1,
                y.clone(),
                ys.clone(),
                out.clone(),
                out_dim,
                in_dim,
                m,
            );
        }
        let _ = backend::read_f32(&out, m * out_dim).unwrap();
        let iters = 3usize;
        let t = Instant::now();
        for _ in 0..iters {
            backend::matmul_scaled(
                hoshino_num::ggml::EQ4,
                w.clone(),
                scale.clone(),
                out_dim,
                1,
                y.clone(),
                ys.clone(),
                out.clone(),
                out_dim,
                in_dim,
                m,
            );
        }
        let _ = backend::read_f32(&out, m * out_dim).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let flops = (m * out_dim * in_dim * 2) as f64;
        println!(
            "{label}: {out_dim}x{in_dim} m={m} {:.1} ms  {:.1} GFLOPS",
            ms,
            flops / (ms / 1000.0) / 1e9
        );
        let out2 = backend::alloc_f32(&device, m * out_dim);
        for _ in 0..2 {
            backend::matmul_eq_fma(
                hoshino_num::ggml::EQ4,
                w.clone(),
                scale.clone(),
                out_dim,
                1,
                x.clone(),
                out2.clone(),
                out_dim,
                in_dim,
                m,
            );
        }
        let _ = backend::read_f32(&out2, m * out_dim).unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            backend::matmul_eq_fma(
                hoshino_num::ggml::EQ4,
                w.clone(),
                scale.clone(),
                out_dim,
                1,
                x.clone(),
                out2.clone(),
                out_dim,
                in_dim,
                m,
            );
        }
        let _ = backend::read_f32(&out2, m * out_dim).unwrap();
        let ms2 = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "{label} eq_fma: {out_dim}x{in_dim} m={m} {:.1} ms  {:.1} GFLOPS",
            ms2,
            flops / (ms2 / 1000.0) / 1e9
        );
    }

    for (label, out_dim, in_dim, by_pair) in [
        ("expert gate/up EQ1", n_ff, n_embd, 0u32),
        ("expert down EQ1", n_embd, n_ff, 1u32),
    ] {
        let row_bytes = in_dim / 256 * block;
        let mut bytes = vec![0u8; out_dim * row_bytes + 4];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i * 17 + 3) & 0xff) as u8;
        }
        for r in 0..out_dim {
            bytes[r * row_bytes] = 0x38;
        }
        let w = backend::upload_bytes(&device, &bytes);
        let w_words = bytes.len() / 4;
        let scale = backend::upload_f32(&device, &vec![0.5f32; out_dim + 4]);
        let n_tokens = 8usize;
        let m_pairs = 64usize;
        let y = backend::upload_f32(&device, &vec![0.1f32; m_pairs * in_dim]);
        let ys = backend::alloc_f32(&device, m_pairs * in_dim / 32);
        let (y, ys) = backend::quantize_q8(
            y,
            backend::alloc_f32(&device, m_pairs * in_dim),
            ys,
            m_pairs * in_dim,
        );
        let pairs = backend::upload_u32(&device, &(0..n_tokens as u32).collect::<Vec<_>>());
        let out = backend::alloc_f32(&device, out_dim * m_pairs);
        for _ in 0..3 {
            backend::matmul_eq_grouped(
                10101,
                w.clone(),
                w_words,
                scale.clone(),
                out_dim,
                1,
                y.clone(),
                ys.clone(),
                pairs.clone(),
                n_tokens,
                out.clone(),
                out_dim,
                in_dim,
                0,
                n_tokens,
                m_pairs,
                0,
                by_pair,
                8,
            );
        }
        let _ = backend::read_f32(&out, out_dim * m_pairs).unwrap();
        let iters = 20usize;
        let t = Instant::now();
        for _ in 0..iters {
            backend::matmul_eq_grouped(
                10101,
                w.clone(),
                w_words,
                scale.clone(),
                out_dim,
                1,
                y.clone(),
                ys.clone(),
                pairs.clone(),
                n_tokens,
                out.clone(),
                out_dim,
                in_dim,
                0,
                n_tokens,
                m_pairs,
                0,
                by_pair,
                8,
            );
        }
        let _ = backend::read_f32(&out, out_dim * m_pairs).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let flops = (n_tokens * out_dim * in_dim * 2) as f64;
        println!(
            "{label}: {out_dim}x{in_dim} n={n_tokens} {:.3} ms  {:.1} GFLOPS",
            ms,
            flops / (ms / 1000.0) / 1e9
        );
    }
}
