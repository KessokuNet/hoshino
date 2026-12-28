//! `hoshino-num` — GGML number formats and quantized block layouts for
//! Hoshino.
//!
//! Holds (1) scalar float conversions (F16/BF16 via `half`, F8E4M3/F8E5M2 via
//! `float8`), (2) one module per GGML quantized block format (`blocks/q4_k`,
//! `q5_k`, `q6_k`, `q8_0`, `q4_0`, `q2_0`, `pq2_0`, `pq2_0m`), each with its block size and field
//! offsets, a plain-Rust `dequant_*` test oracle and a `#[derive(CubeType)]`
//! word type the device kernels read a lane's slice of a block through, and
//! (3) the host scalar dequantization / fused matvec+matmul reference.
//!
//! The plain-Rust dequantizers here are the *test oracle* for the device
//! kernels: the `#[cube]` code in `cube.rs` and the per-format modules is the
//! one implementation of that math, and it compiles to any cubecl runtime; on
//! this host (kikuri) that is Vulkan, because cubecl-cpu's pliron-llvm 0.19
//! does not build against LLVM 23.
//!
//! Layout note: the crate lives in `num/` to match the workspace's short
//! directory names (`core/`, `gguf/`, `kernels/`, `cli/`).

#![allow(non_upper_case_globals)]
pub mod blocks;
pub mod cube;
pub mod floats;
pub mod format;
pub mod simd;

pub use blocks::{
    EQ_BASE, PQ2_0_BLOCK_BYTES, PQ2_0M_BLOCK_BYTES, Pq2Block, Pq2Slice, Q2_0_BLOCK_BYTES,
    Q4_0_BLOCK_BYTES, Q4_0Block, Q4_0Word, Q4_K_BLOCK_BYTES, Q4K_D_OFF, Q4K_DMIN_OFF, Q4K_QS_OFF,
    Q4K_SCALES_OFF, Q4KBlock, Q4KChunk, Q5_K_BLOCK_BYTES, Q5K_D_OFF, Q5K_DMIN_OFF, Q5K_QH_OFF,
    Q5K_QS_OFF, Q5K_SCALES_OFF, Q5KBlock, Q5KChunk, Q5KWord, Q6_K_BLOCK_BYTES, Q6K_D_OFF,
    Q6K_QH_OFF, Q6K_QL_OFF, Q6K_SCALE_OFF, Q6KBlock, Q6KWord, Q8_0_BLOCK_BYTES, Q8_0_QS_OFF,
    Q8_0Block, Q8_0Word, QK_K, QK_PQ2_0, QK_PQ2_0M, QK2_0, QK4_0, QK8_0, block_bytes,
    dequant_matmul_q4k, dequant_matvec, dequant_matvec_q4k, dequant_matvec_q8_0, dequant_pq2_0,
    dequant_pq2_0m, dequant_pq2_0m_row, dequant_q2_0, dequant_q4_0, dequant_q4_k, dequant_q5_k,
    dequant_q6_k, dequant_q8_0, dequant_row, elems_per_block, eq_slice_dot, eq_slice_dot4, ggml,
    iq1_s_chunk, iq1_s_chunk4, iq2_s_chunk, iq2_s_chunk4, iq2_xs_chunk, iq2_xs_chunk4,
    iq2_xxs_chunk, iq2_xxs_chunk4, iq3_s_chunk, iq3_s_chunk4, iq3_xxs_chunk, iq3_xxs_chunk4,
    iq4_nl_chunk, iq4_xs_chunk, iq4_xs_chunk4, load_pq2_slice, load_q4_0_word, load_q4k_chunk,
    load_q4k_word, load_q5k_chunk, load_q5k_word, load_q6k_word, load_q8_0_word, p5_slice_dot,
    quantize_pq2_0m, row_bytes, scale_min_k4, store_pq2_slice, t3_slice_dot, u27_slice_dot,
    u81_slice_dot,
};
pub use cube::*;
pub use floats::{
    BF16, F8E4M3, F8E5M2, F16, bf16_at, bf16_to_f32, f8e4m3_to_f32, f8e5m2_to_f32, f16_at,
    f16_to_f32, f32_at, f32_to_bf16, f32_to_f8e4m3, f32_to_f8e5m2, f32_to_f16,
};
pub use format::QuantFormat;
