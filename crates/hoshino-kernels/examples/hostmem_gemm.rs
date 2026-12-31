//! Decisive probe: run a real GEMM (`matmul_f32`) reading its weight matrix
//! from host memory imported into the GPU address space (zero-copy over PCIe)
//! versus the same weights staged into VRAM. Confirms correctness of the
//! import path and measures the read throughput a kernel actually gets.
//!
//! `cargo run --release -p hoshino-kernels --example hostmem_gemm`

use std::sync::Arc;
use std::time::Instant;

use burn::cubecl::bytes::Bytes;
use cubecl_runtime::storage::{HOST_MEMORY_ALIGNMENT_BYTES, HostRange};
use hoshino_kernels::ops::Ops;

const OUT: usize = 2048;
const IN: usize = 2048;
const M: usize = 64;

fn weights() -> Vec<u8> {
    // Small, finite, deterministic values so the comparison is well-conditioned.
    let f = (OUT * IN) as f32;
    let mut v = Vec::with_capacity(OUT * IN);
    for i in 0..OUT * IN {
        v.push(((i as f32 * 0.001).sin() / f.sqrt()) as f32);
    }
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_ne_bytes());
    }
    b
}

fn main() {
    let client = hoshino_kernels::probe_client();
    if !client.features().host_memory_import {
        println!("no host memory import on this device");
        return;
    }

    let w_bytes = weights();
    let w_len = w_bytes.len();
    assert_eq!(
        w_len % HOST_MEMORY_ALIGNMENT_BYTES,
        0,
        "weights must be 64KiB aligned"
    );

    let x_bytes = vec![0.01f32; IN * M]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect::<Vec<u8>>();
    let out_elems = OUT * M;

    // --- VRAM baseline: weights staged into a device buffer ---
    let w_vram = client.empty(w_len);
    client.write(&w_vram, Bytes::from_bytes_vec(w_bytes.clone()));
    let x = client.empty(x_bytes.len());
    client.write(&x, Bytes::from_bytes_vec(x_bytes.clone()));
    let out_vram = client.empty(out_elems * 4);

    // --- Host-memory weights: imported in place ---
    let mut host = Bytes::zeroed_aligned(w_len, HOST_MEMORY_ALIGNMENT_BYTES).unwrap();
    host.copy_from_slice(&w_bytes);
    let host = Arc::new(host);
    let range = HostRange::new(host.clone(), 0..w_len as u64).expect("host range");
    let w_host = match client.import_host_memory(range) {
        Ok(h) => h,
        Err(e) => {
            println!("import refused: {e:?}");
            return;
        }
    };
    let out_host = client.empty(out_elems * 4);

    let bench = |w: &cubecl_runtime::server::Handle,
                 out: &cubecl_runtime::server::Handle,
                 reps: usize|
     -> f64 {
        // warm
        for _ in 0..2 {
            Ops::matmul_f32(&client, w, &x, out, OUT, IN, M);
        }
        let _ = client.read_one(out.clone()).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            Ops::matmul_f32(&client, w, &x, out, OUT, IN, M);
        }
        let _ = client.read_one(out.clone()).unwrap();
        t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
    };

    let reps = 20;
    let vram_ms = bench(&w_vram, &out_vram, reps);
    let host_ms = bench(&w_host, &out_host, reps);

    let gflop = 2.0 * (OUT * IN * M) as f64 / 1e9;
    println!("out_dim={OUT} in_dim={IN} m={M}  ({gflop:.2} GFLOP/iter)");
    println!(
        "VRAM weights:  {vram_ms:.3} ms/iter  ({:.1} GFLOP/s)",
        gflop / (vram_ms / 1000.0)
    );
    println!(
        "host weights:  {host_ms:.3} ms/iter  ({:.1} GFLOP/s)",
        gflop / (host_ms / 1000.0)
    );

    let a = client.read_one(out_vram.clone()).unwrap().to_vec();
    let b = client.read_one(out_host.clone()).unwrap().to_vec();
    let af: &[f32] = bytemuck_cast(&a);
    let bf: &[f32] = bytemuck_cast(&b);
    let mut maxdiff = 0.0f32;
    let mut maxabs = 0.0f32;
    for (x, y) in af.iter().zip(bf.iter()) {
        maxdiff = maxdiff.max((x - y).abs());
        maxabs = maxabs.max(x.abs());
    }
    println!("max |vram-host| = {maxdiff:.6e}  (max |out| = {maxabs:.3e})");
}

fn bytemuck_cast(b: &[u8]) -> &[f32] {
    // SAFETY: the buffer is f32 words read back from the device.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len() / 4) }
}
