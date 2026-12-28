//! Probe the client write path throughput by buffer size and batching.
//! `cargo run --release -p hoshino-kernels --example writebench`
use burn::cubecl::bytes::Bytes;
use std::time::Instant;

fn main() {
    let client = hoshino_kernels::probe_client();
    for size in [
        256usize * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
    ] {
        let data = vec![0x5au8; size];
        let total = 256 * 1024 * 1024usize;
        let reps = (total / size).max(1);
        let handle = client.empty(size);
        // warm
        for _ in 0..2 {
            client.write(&handle, Bytes::from_bytes_vec(data.clone()));
        }
        let _ = client.read_one(handle.clone()).unwrap();
        let t0 = Instant::now();
        for _ in 0..reps {
            client.write(&handle, Bytes::from_bytes_vec(data.clone()));
        }
        let host_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let _ = client.read_one(handle.clone()).unwrap();
        let drain_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let moved = (size * reps) as f64 / 1e9;
        println!(
            "size={:>4}KiB reps={reps:>4} host={host_ms:.2}ms ({:.2} GB/s) drain={drain_ms:.2}ms total={:.2} GB/s",
            size / 1024,
            moved / (host_ms / 1000.0),
            moved / ((host_ms + drain_ms) / 1000.0)
        );
    }
    // Many small slices into one big buffer, like the expert-slice uploads.
    let slice = 300 * 1024usize;
    let reps = 512;
    let total_big = slice * reps + 4;
    let big = client.empty(total_big);
    let data = vec![0x33u8; slice];
    for _ in 0..8 {
        client.write(&big, Bytes::from_bytes_vec(data.clone()));
    }
    let _ = client.read_one(big.clone()).unwrap();
    let t0 = Instant::now();
    for i in 0..reps {
        let off = i * slice;
        let h = big
            .clone()
            .offset_start(off as u64)
            .offset_end((total_big - off - slice) as u64);
        client.write(&h, Bytes::from_bytes_vec(data.clone()));
    }
    let host_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let _ = client.read_one(big.clone()).unwrap();
    let drain_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "512 x 300KiB: host={host_ms:.2}ms ({:.2} GB/s) drain={drain_ms:.2}ms",
        (slice * reps) as f64 / 1e9 / (host_ms / 1000.0)
    );
}
