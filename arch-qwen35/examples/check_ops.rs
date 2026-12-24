use hoshino_kernels::{ops::Ops, probe_client, quant};
use hoshino_gguf::loader;
use std::path::Path;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let client = probe_client();
    let path = Path::new("/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf");
    let gguf = loader::open_gguf(path).unwrap();
    let emb = gguf.tensor("token_embd.weight").unwrap();
    let ebytes = gguf.read_tensor_bytes_at(emb).unwrap();
    let row = 0usize;
    let nb = emb.shape[0] as usize / 256;
    let row_bytes = &ebytes[row * nb * 210..(row + 1) * nb * 210];
    let expect = quant::dequant_row(14, row_bytes, emb.shape[0] as usize);
    let ids = client.create_from_slice(&{
        let mut b = vec![0u8; 256 * 4];
        b[0..4].copy_from_slice(&0u32.to_le_bytes());
        b
    });
    let out = client.empty(2560 * 4);
    let wfull = client.create_from_slice(row_bytes);
    Ops::embed_q6k(&client, &ids, 256, 0, &wfull, row_bytes.len(), &out, 2560);
    let got = f32s(&client.read_one(out).unwrap());
    let mut md = 0.0f32;
    for i in 0..2560 {
        md = md.max((got[i] - expect[i]).abs());
    }
    println!("embed max_diff={md}");
    for i in 0..8 {
        println!("emb[{i}] got={} expect={}", got[i], expect[i]);
    }

    let t = gguf.tensor("blk.3.ffn_gate.weight").unwrap();
    let in_dim = t.shape[0] as usize;
    let bytes = gguf.read_tensor_bytes_at(t).unwrap();
    let row_bytes = t.size as usize / t.shape[1] as usize;
    let rows = 300usize;
    let w = client.create_from_slice(&bytes[..row_bytes * rows]);
    let x: Vec<f32> = (0..in_dim).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect();
    let xh = client.create_from_slice(&to_bytes(&x));
    let oh = client.empty(rows * 4);
    Ops::matvec(&client, t.kind, &w, &xh, &oh, rows, in_dim);
    let got = f32s(&client.read_one(oh).unwrap());
    let mut md2 = 0.0f32;
    for r in 0..rows {
        let deq = quant::dequant_row(t.kind, &bytes[r * row_bytes..(r + 1) * row_bytes], in_dim);
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += deq[i] * x[i];
        }
        md2 = md2.max((acc - got[r]).abs());
    }
    println!("matvec q4k max_diff={md2}");
}
