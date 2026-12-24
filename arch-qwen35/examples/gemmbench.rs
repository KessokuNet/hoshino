use hoshino_kernels::{ops::Ops, probe_client, quant};
use hoshino_gguf::loader;
use std::path::Path;
use std::time::Instant;
fn main() {
    let path = Path::new("/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
    let gguf = loader::open_gguf(path).unwrap();
    let c = probe_client();
    for name in ["blk.0.ffn_gate.weight", "blk.0.attn_qkv.weight", "token_embd.weight"] {
        let t = gguf.tensor(name).unwrap();
        let bytes = gguf.read_tensor_bytes_at(t).unwrap();
        let in_dim = t.shape[0] as usize;
        let out_dim = t.shape[1] as usize;
        let w = c.create_from_slice(&bytes);
        let x: Vec<f32> = vec![0.01; in_dim];
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xh = c.create_from_slice(&xb);
        let oh = c.empty(out_dim*4);
        // warmup
        Ops::matvec(&c, t.kind, &w, &xh, &oh, out_dim, in_dim);
        let _ = c.read_one(oh.clone());
        let n = if name == "token_embd.weight" { 3 } else { 20 };
        let t0 = Instant::now();
        for _ in 0..n {
            Ops::matvec(&c, t.kind, &w, &xh, &oh, out_dim, in_dim);
        }
        let _ = c.read_one(oh.clone());
        let ms = t0.elapsed().as_secs_f64()*1000.0/n as f64;
        let gb = bytes.len() as f64 / 1e9;
        println!("{name} kind={} out={} in={} {:.2}ms/launch eff_bw={:.1}GB/s", t.kind, out_dim, in_dim, ms, gb/(ms/1000.0));
    }
}
