//! Prefill GEMM throughput probe at qwen4exp shapes.
//! `cargo bench -p hoshino-kernels --bench prefillbench`
use criterion::{Criterion, criterion_group, criterion_main};
use hoshino_kernels::ops::Ops;
use hoshino_num::QuantFormat;

fn bench_matmul(
    c: &mut Criterion,
    group: &str,
    fmt: QuantFormat,
    out_dim: usize,
    in_dim: usize,
    m: usize,
) {
    let client = hoshino_kernels::probe_client();
    let block = fmt.block_bytes;
    let nblocks = in_dim / 256;
    let row_bytes = nblocks * block;
    let mut w = vec![0u8; row_bytes * out_dim + 4];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 17 + 3) & 0xff) as u8;
    }
    let scale = hoshino_num::f32_to_f16(0.5).to_le_bytes();
    for r in 0..out_dim {
        for b in 0..nblocks {
            let s = r * row_bytes + b * block;
            w[s..s + 2].copy_from_slice(&scale);
        }
    }
    let x: Vec<f32> = (0..m * in_dim)
        .map(|i| ((i % 61) as f32) * 0.02 - 0.5)
        .collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wh = client.create_from_slice(&w);
    let xh = client.create_from_slice(&xb);
    let y = client.empty(m * in_dim * 4);
    let ys = client.empty(m * in_dim / 32 * 4);
    let out = client.empty(m * out_dim * 4);
    Ops::quantize_q8(&client, &xh, &y, &ys, m * in_dim);
    for _ in 0..2 {
        Ops::matmul(&client, fmt, &wh, &y, &ys, &out, out_dim, in_dim, m);
    }
    let _ = client.read_one(out.clone()).unwrap();
    let name = format!("{:?} {}x{} m={}", fmt.name, out_dim, in_dim, m);
    c.bench_function(&format!("{group}/{name}"), |b| {
        b.iter(|| {
            Ops::matmul(&client, fmt, &wh, &y, &ys, &out, out_dim, in_dim, m);
            let _ = client.read_one(out.clone()).unwrap();
        })
    });
}

fn prefillbench(c: &mut Criterion) {
    for m in [8usize, 64, 240] {
        bench_matmul(c, "gdn", QuantFormat::Q4_K, 8192, 2048, m);
        bench_matmul(c, "expert", QuantFormat::IQ2_XXS, 512, 2048, m);
        bench_matmul(c, "expert", QuantFormat::IQ3_S, 2048, 512, m);
        bench_matmul(c, "shexp", QuantFormat::Q8_0, 512, 2048, m);
        bench_matmul(c, "hc", QuantFormat::Q8_0, 256, 8192, m);
        bench_matmul(c, "hc", QuantFormat::Q8_0, 8192, 256, m);
    }
}

criterion_group!(benches, prefillbench);
criterion_main!(benches);
