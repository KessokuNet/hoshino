// Prints the first Q4_K tensor's name/shape, its first block (hex), and the
// first 8 dequantized values (f32 bits) of its first row, so an independent
// implementation can cross-check. Run: cargo run -p hoshino-num --example real_check
use std::path::PathBuf;
fn main() {
    let path =
        PathBuf::from(std::env::var("HOSHINO_Q4K_GGUF").unwrap_or_else(|_| {
            "/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf".into()
        }));
    let file = hoshino_gguf::open_gguf(&path).expect("open");
    let t = file
        .tensors
        .iter()
        .find(|t| t.kind == hoshino_num::ggml::Q4_K && t.shape.len() >= 2)
        .expect("Q4_K tensor");
    let in_dim = t.shape[0] as usize;
    let row_bytes = hoshino_num::row_bytes(t.kind, in_dim).unwrap();
    let bytes = file.read_tensor_bytes(&t.name).unwrap();
    let row = hoshino_num::dequant_row(t.kind, &bytes[..row_bytes], in_dim).unwrap();
    println!("tensor={} shape={:?}", t.name, t.shape);
    println!(
        "first_block_hex={}",
        bytes[..hoshino_num::Q4_K_BLOCK_BYTES]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    println!(
        "first8_bits={:?}",
        row[..8]
            .iter()
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect::<Vec<_>>()
    );
    println!("first8={:?}", &row[..8]);
}
