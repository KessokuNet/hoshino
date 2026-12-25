//! Streaming roofline probe: sums the raw weight words with no dequant and no
//! activation read, to separate memory from ALU cost. `cargo run --release -p
//! hoshino-core --example readbench -- <model.gguf>`.
use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use hoshino_gguf::loader;
use hoshino_kernels::probe_client;
use std::path::PathBuf;
use std::time::Instant;

#[cube(launch)]
pub fn sum_words(w: &[u32], out: &mut [f32], words: usize) {
    let i = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 256usize
        + UNIT_POS_X as usize;
    if i < words {
        let v = w[i];
        let s = plane_sum(f32::cast_from(v));
        if UNIT_POS_X == 0u32 {
            out[i % 1024usize] = s;
        }
    }
}

fn arg(handle: &cubecl_runtime::server::Handle, len: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

fn main() {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: readbench <model.gguf>"),
    );
    let gguf = loader::open_gguf(&path).unwrap();
    let c: Client = probe_client();
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_down.weight",
        "token_embd.weight",
    ] {
        let t = gguf.tensor(name).unwrap();
        let bytes = gguf.read_tensor_bytes_at(t).unwrap();
        let mut padded = bytes.clone();
        padded.extend_from_slice(&[0u8; 4]);
        let words = padded.len() / 4;
        let w = c.create_from_slice(&padded);
        let out = c.empty(1024 * 4);
        let n = if name == "token_embd.weight" { 5 } else { 40 };
        let groups = words.div_ceil(256);
        let gx = groups.min(65535);
        let cnt = || CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
        let dim = || CubeDim::new_1d(256);
        unsafe {
            sum_words::launch(&c, cnt(), dim(), arg(&w, words), arg(&out, 1024), words);
        }
        let _ = c.read_one(out.clone());
        let t0 = Instant::now();
        for _ in 0..n {
            unsafe {
                sum_words::launch(&c, cnt(), dim(), arg(&w, words), arg(&out, 1024), words);
            }
        }
        let _ = c.read_one(out.clone());
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let gb = bytes.len() as f64 / 1e9;
        println!(
            "{name} raw read {}MB {:.2}ms {:.1}GB/s",
            bytes.len() / (1024 * 1024),
            ms,
            gb / (ms / 1000.0)
        );
    }
}
