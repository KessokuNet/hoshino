//! Real-GGUF cross-check: dequantize the first row of a real Q4_K tensor
//! from the Qwen3.5-4B Q4_K_M file and compare against golden values
//! produced by an independent Python implementation of the ggml Q4_K
//! spec (see the task report). Skipped when the file is absent; set
//! `HOSHINO_Q4K_GGUF` to override the default path.

use std::path::PathBuf;

const DEFAULT: &str = "/mnt/scratch/hf/hub/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf";

#[test]
fn real_q4k_first_row_matches_golden() {
    let path = PathBuf::from(std::env::var("HOSHINO_Q4K_GGUF").unwrap_or_else(|_| DEFAULT.into()));
    if !path.exists() {
        eprintln!("skipping real-GGUF check: {} not present", path.display());
        return;
    }
    let file = hoshino_gguf::open_gguf(&path).expect("open real GGUF");
    let t = file
        .tensors
        .iter()
        .find(|t| t.kind == hoshino_num::ggml::Q4_K && t.shape.len() >= 2)
        .expect("a Q4_K tensor with >=2 dims");
    assert_eq!(t.block_bytes(), Some(hoshino_num::Q4_K_BLOCK_BYTES));
    let in_dim = t.shape[0] as usize;
    let row_bytes = hoshino_num::row_bytes(t.kind, in_dim).unwrap();
    let bytes = file.read_tensor_bytes(&t.name).expect("read tensor");
    assert!(bytes.len() >= row_bytes);
    let row = hoshino_num::dequant_row(t.kind, &bytes[..row_bytes], in_dim).unwrap();
    assert!(
        row.iter().all(|v| v.is_finite()),
        "non-finite in dequantized row"
    );
    // Golden bits for blk.0.attn_gate.weight[..4], produced by an
    // independent Python implementation of the ggml Q4_K spec applied to
    // the same first block (bitwise match, see task report).
    assert_eq!(t.name, "blk.0.attn_gate.weight");
    let gold_bits: Vec<u32> = row[..4].iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        gold_bits,
        vec![0xbace_6000, 0xbc0c_3500, 0xbc7e_9e00, 0xbace_6000]
    );
    let row2 = hoshino_num::dequant_row(t.kind, &bytes[..row_bytes], in_dim).unwrap();
    assert_eq!(row, row2);
}
