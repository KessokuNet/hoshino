//! Register-blocked tile GEMM against the per-lane shared-memory GEMM on the
//! same quantized weights and activations, so the accumulation shape is the
//! only difference. Both are checked against the fused kernel before timing.
//!
//! ```text
//! cargo run --release -p hoshino-kernels --example tile_gemm_bench
//! ```
use hoshino_kernels::backend;
use std::time::Instant;

const OUT: usize = 2048;
const IN: usize = 2048;
const Q8_0: u32 = 8;

/// Q8_0 rows: 34-byte blocks, one f16 scale (1/64) and 32 int8 codes.
fn pack(seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 24) as u8
    };
    let mut out = Vec::with_capacity(OUT * IN / 32 * 34);
    for _ in 0..OUT * (IN / 32) {
        out.push(0x00);
        out.push(0x24); // f16 1/64
        for _ in 0..32 {
            out.push(next());
        }
    }
    out
}

fn main() {
    let device = backend::vulkan_device();
    let packed = pack(7);
    let w_dev = backend::upload_bytes(&device, &packed);
    let w_words = packed.len() / 4;

    for &m in &[64usize, 256, 961] {
        let x: Vec<f32> = (0..m * IN)
            .map(|i| ((i as f32 * 0.017).sin() * 1.7) + 0.3 * ((i % 13) as f32))
            .collect();
        let x_dev = backend::upload_f32(&device, &x);
        let y = backend::alloc_f32(&device, m * IN);
        let ys = backend::alloc_f32(&device, m * IN / 32);
        backend::quantize_q8(x_dev, y.clone(), ys.clone(), m * IN);

        let out_tile = backend::alloc_f32(&device, m * OUT);
        let out_lds = backend::alloc_f32(&device, m * OUT);
        let out_ref = backend::alloc_f32(&device, m * OUT);

        backend::tile_gemm(
            Q8_0,
            w_dev.clone(),
            w_words,
            y.clone(),
            ys.clone(),
            out_tile.clone(),
            OUT,
            IN,
            m,
        );
        backend::matmul_mm_lds(
            Q8_0,
            w_dev.clone(),
            w_words,
            y.clone(),
            ys.clone(),
            out_lds.clone(),
            OUT,
            IN,
            m,
        );
        backend::matmul(
            Q8_0,
            w_dev.clone(),
            y.clone(),
            ys.clone(),
            out_ref.clone(),
            OUT,
            IN,
            m,
        );

        let tile = backend::read_f32(&out_tile, m * OUT).expect("read tile");
        let lds = backend::read_f32(&out_lds, m * OUT).expect("read lds");
        let base = backend::read_f32(&out_ref, m * OUT).expect("read ref");
        let err = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
                .fold(0.0f32, f32::max)
        };
        let e_tile = err(&tile, &base);
        let e_lds = err(&lds, &base);

        let flops = 2.0 * (OUT as f64) * (IN as f64) * (m as f64);
        let time = |f: &dyn Fn()| {
            backend::sync();
            let t = Instant::now();
            for _ in 0..3 {
                f();
            }
            backend::sync();
            t.elapsed().as_secs_f64() / 3.0
        };
        let t_tile = time(&|| {
            backend::tile_gemm(
                Q8_0,
                w_dev.clone(),
                w_words,
                y.clone(),
                ys.clone(),
                out_tile.clone(),
                OUT,
                IN,
                m,
            );
        });
        let t_lds = time(&|| {
            backend::matmul_mm_lds(
                Q8_0,
                w_dev.clone(),
                w_words,
                y.clone(),
                ys.clone(),
                out_lds.clone(),
                OUT,
                IN,
                m,
            );
        });
        let t_fused = time(&|| {
            backend::matmul(
                Q8_0,
                w_dev.clone(),
                y.clone(),
                ys.clone(),
                out_ref.clone(),
                OUT,
                IN,
                m,
            );
        });
        println!(
            "m={m:4}  tile {:7.1} GFLOP/s (err {e_tile:.2e})   lds {:7.1} GFLOP/s (err {e_lds:.2e})   fused {:7.1} GFLOP/s",
            flops / t_tile / 1e9,
            flops / t_lds / 1e9,
            flops / t_fused / 1e9
        );
    }
}
