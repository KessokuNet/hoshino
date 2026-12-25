//! Quantized matvec bandwidth bench: `cargo run --release -p hoshino-core
//! --example gemmbench -- <model.gguf>`. Reports ms/launch and effective GB/s
//! per weight tensor, and the decode-relevant matrices first.
use hoshino_gguf::loader;
use hoshino_kernels::{ops::Ops, probe_client};
use hoshino_num::QuantFormat;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("usage: gemmbench <model.gguf>"),
    );
    let gguf = loader::open_gguf(&path).unwrap();
    let c = probe_client();
    for name in [
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.ffn_down.weight",
        "blk.0.ssm_alpha.weight",
        "token_embd.weight",
    ] {
        let t = gguf.tensor(name).unwrap();
        let bytes = gguf.read_tensor_bytes_at(t).unwrap();
        let in_dim = t.shape[0] as usize;
        let out_dim = t.shape[1] as usize;
        let mut padded = bytes.clone();
        padded.extend_from_slice(&[0u8; 4]);
        let w = c.create_from_slice(&padded);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh = c.create_from_slice(&xb);
        let yh = c.empty(in_dim * 4);
        let ysh = c.empty(in_dim / 32 * 4);
        Ops::quantize_q8(&c, &xh, &yh, &ysh, in_dim);
        let oh = c.empty(out_dim * 4);
        // Warm the card out of its idle DPM state before timing anything:
        // the first kernels of a run pay for the clock ramp.
        let warm = if name == "token_embd.weight" { 20 } else { 300 };
        let fmt = QuantFormat::from_kind(t.kind).unwrap();
        for _ in 0..warm {
            Ops::matvec(&c, fmt, &w, &yh, &ysh, &oh, out_dim, in_dim);
        }
        c.read_one(oh.clone()).expect("matvec read");
        let n = if name == "token_embd.weight" { 5 } else { 40 };
        let t0 = Instant::now();
        for _ in 0..n {
            Ops::matvec(&c, fmt, &w, &yh, &ysh, &oh, out_dim, in_dim);
        }
        c.read_one(oh.clone()).expect("matvec read");
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        let gb = bytes.len() as f64 / 1e9;
        println!(
            "{name} {} out={} in={} {:.2}ms/launch eff_bw={:.1}GB/s",
            fmt.name,
            out_dim,
            in_dim,
            ms,
            gb / (ms / 1000.0)
        );
    }
}
