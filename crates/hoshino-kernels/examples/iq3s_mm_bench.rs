//! IQ3_S int8 expert GEMM: register-blocked over tokens, checked against an
//! integer oracle and timed on every backend that can run it.
//!
//! wgpu takes the portable int32 path, HIP the packed `v_mad_i32_i24` one; the
//! portable path is timed on HIP too, so the packing's contribution shows up
//! separately from the tiling's.
//!
//! ```text
//! cargo run --release -p hoshino-kernels --example iq3s_mm_bench
//! PATH="/opt/rocm/bin:$PATH" CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850 \
//!  HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm cargo run --release -p hoshino-kernels \
//!  --features rocm --example iq3s_mm_bench
//! ```
use cubecl_runtime::client::Client;
use cubecl_runtime::server::Handle;
use hoshino_kernels::ops::iq3s;
use std::time::Instant;

const BLOCK_BYTES: usize = 110;
const QK_K: usize = 256;

fn u32s(client: &Client, values: &[u32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn f32s(client: &Client, values: &[f32]) -> Handle {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    client.create_from_slice(&bytes)
}

fn read_f32(client: &Client, handle: &Handle, n: usize) -> Vec<f32> {
    client
        .read(vec![handle.clone()])
        .expect("read back")
        .pop()
        .expect("read back")
        .chunks_exact(4)
        .take(n)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rng(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

/// The int8 code of value `g` of sub-block `s` in `block`, as the oracle decodes it.
fn code_at(block: &[u8], s: usize, g: usize) -> i32 {
    let qs = &block[2..66];
    let qh = block[66 + s] as u32;
    let signs = &block[74..106];
    let qsi = (s / 2) * 16 + (s % 2) * 8;
    let signi = (s / 2) * 8 + (s % 2) * 4;
    let l = g / 8;
    let idx = if g % 8 < 4 {
        (qs[qsi + 2 * l] as u32 | ((qh << (8 - 2 * l)) & 256)) as usize
    } else {
        (qs[qsi + 2 * l + 1] as u32 | ((qh << (7 - 2 * l)) & 256)) as usize
    };
    let word = hoshino_num::blocks::iq::iq3s_grid[idx];
    let byte = ((word >> (8 * (g % 4))) & 0xFF) as i32;
    if signs[signi + l] & (1 << (g % 8)) != 0 {
        -byte
    } else {
        byte
    }
}

fn code(v: f32) -> i32 {
    let c = v as i32;
    c.clamp(-127, 127)
}

/// Random IQ3_S weights plus their word-aligned upload form.
fn make_weights(out_dim: usize, nb: usize, seed: u64) -> (Vec<u8>, Vec<u32>) {
    let row_bytes = BLOCK_BYTES * nb;
    let mut blocks = vec![0u8; out_dim * row_bytes];
    let mut state = seed;
    for row in 0..out_dim {
        for b in 0..nb {
            let base = row * row_bytes + b * BLOCK_BYTES;
            let blk = &mut blocks[base..base + BLOCK_BYTES];
            blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            for byte in blk[2..].iter_mut() {
                *byte = rng(&mut state) as u8;
            }
        }
    }
    let mut words = vec![0u32; blocks.len() / 4 + 1];
    for (i, word) in words.iter_mut().take(blocks.len() / 4).enumerate() {
        *word = u32::from_le_bytes([
            blocks[4 * i],
            blocks[4 * i + 1],
            blocks[4 * i + 2],
            blocks[4 * i + 3],
        ]);
    }
    (blocks, words)
}

/// Quantizes `tokens x in_dim` activations to the int8 layout the kernel reads.
fn quantize(tokens: usize, in_dim: usize) -> (Vec<u32>, Vec<f32>, Vec<i32>) {
    let activations: Vec<f32> = (0..tokens * in_dim)
        .map(|i| {
            let v = i as f32 * 0.37 + 1.0;
            if i % 3 == 0 { -v } else { v * 0.5 }
        })
        .collect();
    let mut x = vec![0u32; tokens * in_dim / 4];
    let mut xs = vec![0f32; tokens * in_dim / 32];
    let mut codes = vec![0i32; tokens * in_dim];
    for blk in 0..tokens * in_dim / 32 {
        let base = blk * 32;
        let amax = activations[base..base + 32]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for k in 0..8 {
            let mut word = 0u32;
            for j in 0..4 {
                let v = activations[base + 4 * k + j] * inv;
                let r = if v >= 0.0 { v + 0.5 } else { v - 0.5 };
                let q = code(r);
                codes[base + 4 * k + j] = q;
                word |= (q as u32 & 0xFF) << (8 * j);
            }
            x[base / 4 + k] = word;
        }
        xs[blk] = d;
    }
    (x, xs, codes)
}

/// Checks one backend's arithmetic against the host oracle on a size it can afford.
fn check_oracle(client: &Client, label: &str, path: iq3s::Path) {
    let (out_dim, in_dim, tokens) = (16usize, 512usize, 8usize);
    let nb = in_dim / QK_K;
    let row_bytes = BLOCK_BYTES * nb;
    let (blocks, words) = make_weights(out_dim, nb, 0x9E37_79B9_7F4A_7C15);
    let (x, xs, codes) = quantize(tokens, in_dim);
    let hw = u32s(client, &words);
    let hx = u32s(client, &x);
    let hxs = f32s(client, &xs);

    let mut want = vec![0f64; tokens * out_dim];
    for t in 0..tokens {
        for row in 0..out_dim {
            let mut sum = 0f64;
            for b in 0..nb {
                let block = &blocks[row * row_bytes + b * BLOCK_BYTES..][..BLOCK_BYTES];
                for s in 0..8 {
                    let step = if s % 2 == 0 {
                        block[106 + s / 2] & 0x0F
                    } else {
                        (block[106 + s / 2] >> 4) & 0x0F
                    } as f64;
                    let mut part = 0i64;
                    for g in 0..32 {
                        let idx = b * QK_K + s * 32 + g;
                        part += code_at(block, s, g) as i64 * codes[t * in_dim + idx] as i64;
                    }
                    sum +=
                        part as f64 * (1.0 + 2.0 * step) * xs[t * in_dim / 32 + b * 8 + s] as f64;
                }
            }
            want[t * out_dim + row] = sum;
        }
    }

    let out = client.empty(tokens * out_dim * 4);
    launch(
        client, path, &hw, &words, &hx, &x, &hxs, &xs, &out, out_dim, in_dim, tokens,
    );
    let got = read_f32(client, &out, tokens * out_dim);
    let mut bad = 0usize;
    let mut worst = 0f64;
    for i in 0..tokens * out_dim {
        let rel = ((got[i] as f64 - want[i]).abs()) / (want[i].abs().max(1e-6));
        worst = worst.max(rel);
        if rel > 1e-4 {
            bad += 1;
        }
    }
    println!(
        "{label}: {bad} mismatches over {}, worst relative {worst:.3e}",
        tokens * out_dim
    );
    assert_eq!(bad, 0, "{label} disagrees with the oracle");
}

/// Times one backend at the real expert shape: 512 outputs, 2048 inputs.
fn throughput(client: &Client, label: &str, path: iq3s::Path) -> f64 {
    let (out_dim, in_dim) = (512usize, 2048usize);
    let (_blocks, words) = make_weights(out_dim, in_dim / QK_K, 0x1234_5678_9ABC_DEF1);
    let tokens = 1024usize;
    let (x, xs, _) = quantize(tokens, in_dim);
    let hw = u32s(client, &words);
    let hx = u32s(client, &x);
    let hxs = f32s(client, &xs);
    let out = client.empty(tokens * out_dim * 4);
    let flops = 2.0 * out_dim as f64 * in_dim as f64 * tokens as f64;

    for _ in 0..3 {
        launch(
            client, path, &hw, &words, &hx, &x, &hxs, &xs, &out, out_dim, in_dim, tokens,
        );
    }
    let _ = client.read(vec![out.clone()]);
    let n = 10;
    let t0 = Instant::now();
    for _ in 0..n {
        launch(
            client, path, &hw, &words, &hx, &x, &hxs, &xs, &out, out_dim, in_dim, tokens,
        );
    }
    let _ = client.read(vec![out.clone()]);
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let gflops = flops / (ms / 1000.0) / 1e9;
    println!(
        "{label}: {ms:.2} ms  {gflops:.1} GFLOP/s  ({:.1} tok/s of expert work)",
        tokens as f64 / (ms / 1000.0)
    );
    gflops
}

#[allow(clippy::too_many_arguments)]
fn launch(
    client: &Client,
    path: iq3s::Path,
    w: &Handle,
    words: &[u32],
    x: &Handle,
    xw: &[u32],
    xs: &Handle,
    xsf: &[f32],
    out: &Handle,
    out_dim: usize,
    in_dim: usize,
    tokens: usize,
) {
    iq3s::launch(
        client,
        w,
        words.len(),
        x,
        xw.len(),
        xs,
        xsf.len(),
        out,
        tokens * out_dim,
        out_dim,
        in_dim,
        tokens,
        0usize,
        0usize,
        0usize,
        0usize,
        path,
    );
}

fn main() {
    let mut results = Vec::new();

    let client = hoshino_kernels::probe_client();
    check_oracle(&client, "wgpu portable", iq3s::Path::Portable);
    results.push((
        "wgpu portable",
        throughput(&client, "wgpu portable", iq3s::Path::Portable),
    ));

    #[cfg(feature = "rocm")]
    {
        let client = hoshino_kernels::hip_client();
        check_oracle(&client, "hip packed", iq3s::Path::Packed);
        check_oracle(&client, "hip portable", iq3s::Path::Portable);
        results.push((
            "hip packed",
            throughput(&client, "hip packed", iq3s::Path::Packed),
        ));
        results.push((
            "hip portable",
            throughput(&client, "hip portable", iq3s::Path::Portable),
        ));
    }

    println!("\nGFLOP/s at 512x2048, 1024 tokens");
    for (label, gflops) in results {
        println!("{label:>14}: {gflops:7.1}");
    }
}
