//! Per-op launch and GPU cost at qwen4exp shapes.
use hoshino_kernels::backend;
use std::time::Instant;

fn packed(
    block: usize,
    rows: usize,
    cols: usize,
    device: &burn::tensor::Device,
) -> backend::Tensor<1> {
    let rb = cols / 256 * block;
    let mut bytes = vec![0u8; rb * rows + 4];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = ((i * 17 + 3) & 0xff) as u8;
    }
    bytes[0] = 0x38;
    backend::upload_bytes(device, &bytes)
}

fn bench_matvec(label: &str, kind: u32, rows: usize, cols: usize, device: &burn::tensor::Device) {
    let block = match kind {
        hoshino_num::ggml::EQ1 => 35,
        hoshino_num::ggml::EQ4 => 134,
        hoshino_num::ggml::IQ2_XXS => 66,
        hoshino_num::ggml::IQ2_XS => 74,
        hoshino_num::ggml::IQ3_S => 110,
        hoshino_num::ggml::IQ4_XS => 136,
        hoshino_num::ggml::Q5_K => 176,
        hoshino_num::ggml::Q8_0 => 34,
        hoshino_num::ggml::BF16 => 512,
        _ => 4,
    };
    let w = if kind == 0 {
        backend::upload_f32(device, &vec![0.01f32; rows * cols])
    } else {
        packed(block, rows, cols, device)
    };
    let x = backend::upload_f32(device, &vec![0.1f32; cols]);
    let (y, ys) = if kind == 0 {
        (x.clone(), backend::upload_f32(device, &[0.0]))
    } else {
        backend::quantize_q8(
            x.clone(),
            backend::alloc_f32(device, cols),
            backend::alloc_f32(device, cols / 32),
            cols,
        )
    };
    let out = backend::alloc_f32(device, rows);
    let n = 100usize;
    for _ in 0..10 {
        backend::matvec(
            kind,
            w.clone(),
            y.clone(),
            ys.clone(),
            out.clone(),
            rows,
            cols,
        );
    }
    let _ = backend::read_f32(&out, rows).unwrap();
    let t0 = Instant::now();
    for _ in 0..n {
        backend::matvec(
            kind,
            w.clone(),
            y.clone(),
            ys.clone(),
            out.clone(),
            rows,
            cols,
        );
    }
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    let t1 = Instant::now();
    let _ = backend::read_f32(&out, rows).unwrap();
    let drain_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{label:22} {rows}x{cols} kind={kind} cpu={:.1}us/launch batch_drain={drain_ms:.2}ms ({}us each)",
        cpu_ms * 1000.0,
        drain_ms * 1000.0 / n as f64
    );
}

fn bench_iq_slots(
    device: &burn::tensor::Device,
    label: &str,
    kind: u32,
    block: usize,
    rows: usize,
    cols: usize,
) {
    let slice_bytes = rows * (cols / 256) * block;
    let n_exp = 8usize;
    let mut arena = vec![0u8; slice_bytes * n_exp + 4];
    for (i, b) in arena.iter_mut().enumerate() {
        *b = ((i * 17 + 3) & 0xff) as u8;
    }
    let w = backend::upload_bytes(device, &arena);
    let slots = backend::upload_u32(device, &(0..n_exp as u32).collect::<Vec<_>>());
    let x = backend::upload_f32(device, &vec![0.1f32; cols]);
    let (y, ys) = backend::quantize_q8(
        x,
        backend::alloc_f32(device, cols),
        backend::alloc_f32(device, cols / 32),
        cols,
    );
    let out = backend::alloc_f32(device, n_exp * rows);
    for _ in 0..10 {
        backend::matvec_iq_slots(
            kind,
            w.clone(),
            slots.clone(),
            slice_bytes,
            y.clone(),
            ys.clone(),
            out.clone(),
            n_exp,
            rows,
            cols,
            0,
        );
    }
    let _ = backend::read_f32(&out, n_exp * rows).unwrap();
    let n = 50usize;
    let t = Instant::now();
    for _ in 0..n {
        backend::matvec_iq_slots(
            kind,
            w.clone(),
            slots.clone(),
            slice_bytes,
            y.clone(),
            ys.clone(),
            out.clone(),
            n_exp,
            rows,
            cols,
            0,
        );
    }
    let _ = backend::read_f32(&out, n_exp * rows).unwrap();
    println!(
        "{label:22} 8x{rows}x{cols} kind={kind} {:.1}us/launch",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
}

fn main() {
    let device = backend::vulkan_device();
    bench_iq_slots(
        &device,
        "iq_slots iq2xxs",
        hoshino_num::ggml::IQ2_XXS,
        66,
        512,
        2048,
    );
    bench_iq_slots(
        &device,
        "iq_slots iq3s",
        hoshino_num::ggml::IQ3_S,
        110,
        2048,
        512,
    );
    bench_matvec("expert gate/up", hoshino_num::ggml::EQ1, 512, 2048, &device);
    bench_matvec("expert down", hoshino_num::ggml::EQ1, 2048, 512, &device);
    bench_matvec("attn_q", hoshino_num::ggml::EQ4, 8192, 2048, &device);
    bench_matvec("attn_output", hoshino_num::ggml::EQ4, 2048, 4096, &device);
    bench_matvec("hc up", hoshino_num::ggml::EQ4, 256, 8192, &device);
    bench_matvec("hc down", hoshino_num::ggml::EQ4, 8192, 260, &device);
    bench_matvec("router f32", 0, 256, 2048, &device);
    bench_matvec(
        "gsq gate/up iq2xxs",
        hoshino_num::ggml::IQ2_XXS,
        512,
        2048,
        &device,
    );
    bench_matvec(
        "gsq down iq3s",
        hoshino_num::ggml::IQ3_S,
        2048,
        512,
        &device,
    );
    bench_matvec(
        "gsq gate/up iq3s",
        hoshino_num::ggml::IQ3_S,
        512,
        2048,
        &device,
    );
    bench_matvec(
        "dense attn_q iq4xs",
        hoshino_num::ggml::IQ4_XS,
        8192,
        2048,
        &device,
    );
    bench_matvec(
        "dense gdn_qkv iq4xs",
        hoshino_num::ggml::IQ4_XS,
        12288,
        2048,
        &device,
    );
    bench_matvec(
        "dense attn_out iq4xs",
        hoshino_num::ggml::IQ4_XS,
        2048,
        4096,
        &device,
    );
    bench_matvec(
        "dense ssm_out q5k",
        hoshino_num::ggml::Q5_K,
        2048,
        4096,
        &device,
    );
    bench_matvec(
        "dense shexp q8_0",
        hoshino_num::ggml::Q8_0,
        512,
        2048,
        &device,
    );
    bench_matvec(
        "dense hc up q8_0",
        hoshino_num::ggml::Q8_0,
        256,
        8192,
        &device,
    );
    bench_matvec(
        "dense gdn_qkv bf16",
        hoshino_num::ggml::BF16,
        12288,
        2048,
        &device,
    );
    bench_matvec(
        "dense attn_q bf16",
        hoshino_num::ggml::BF16,
        8192,
        2048,
        &device,
    );

    let n = 200usize;
    let a = backend::upload_f32(&device, &vec![0.2f32; 2048]);
    let b = backend::upload_f32(&device, &vec![0.3f32; 2048]);
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::swiglu(a.clone(), b.clone());
    }
    println!(
        "swiglu async cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::axpy(a.clone(), b.clone(), 0.5, 2048);
    }
    println!(
        "axpy async cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::upload_f32(&device, &[0.0]);
    }
    println!(
        "upload_f32([0.0]) async cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::upload_f32(&device, &vec![0.0f32; 8192]);
    }
    println!(
        "upload_f32(8192) async cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::alloc_f32(&device, 2048);
    }
    println!(
        "alloc cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::quantize_q8(
            a.clone(),
            backend::alloc_f32(&device, 2048),
            backend::alloc_f32(&device, 64),
            2048,
        );
    }
    println!(
        "quantize_q8 async cpu={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..n {
        let _ = backend::read_f32(&a, 2048).unwrap();
    }
    println!(
        "read_f32 sync={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );

    // Arena write cost: 143 KiB slices into a 686 MB buffer.
    let slot_bytes = 143_360usize;
    let arena = backend::alloc_f32(&device, slot_bytes / 4 * 4800);
    let slice = vec![7u8; slot_bytes];
    let t = Instant::now();
    for i in 0..n {
        backend::write_bytes_at(&arena, (i % 64) * slot_bytes, &slice);
    }
    let cpu_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
    let t = Instant::now();
    let _ = backend::read_f32(&a, 16).unwrap();
    println!(
        "arena write async cpu={cpu_us:.1}us (drain is the 688MB read; sync via small buf: {:.1}ms)",
        t.elapsed().as_secs_f64() * 1e3
    );
    // Per-write GPU cost when the queue is idle (sync with a small buffer).
    let sync = backend::alloc_f32(&device, 64);
    let t = Instant::now();
    for i in 0..32 {
        backend::write_bytes_at(&arena, (i % 64) * slot_bytes, &slice);
        let _ = backend::read_f32(&sync, 1).unwrap();
    }
    println!(
        "write+sync each={:.1}us",
        t.elapsed().as_secs_f64() * 1e6 / 32.0
    );
    // Batch of 64 writes into the arena, then one sync.
    let t = Instant::now();
    for i in 0..64 {
        backend::write_bytes_at(&arena, (i % 64) * slot_bytes, &slice);
    }
    let _ = backend::read_f32(&sync, 1).unwrap();
    println!(
        "64 writes + sync total={:.2}ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    // Write with the queue full of matvecs: does the write drain the queue?
    let x2 = backend::upload_f32(&device, &vec![0.1f32; 2048]);
    let (y2, ys2) = backend::quantize_q8(
        x2.clone(),
        backend::alloc_f32(&device, 2048),
        backend::alloc_f32(&device, 64),
        2048,
    );
    let w2 = packed(35, 512, 2048, &device);
    let t = Instant::now();
    for i in 0..64 {
        backend::matvec(
            hoshino_num::ggml::EQ1,
            w2.clone(),
            y2.clone(),
            ys2.clone(),
            backend::alloc_f32(&device, 512),
            512,
            2048,
        );
        backend::write_bytes_at(&arena, (i % 64) * slot_bytes, &slice);
    }
    let _ = backend::read_f32(&arena, 16).unwrap();
    println!(
        "interleaved matvec+write={:.1}us each",
        t.elapsed().as_secs_f64() * 1e6 / 64.0
    );
}
