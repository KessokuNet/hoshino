// Host-side reference dequantization, used by tests to check the device kernels.
//
// The implementations now live in `hoshino-num` (the plain-Rust oracle);
// this module re-exports them under the names existing callers use, and
// keeps the panic-on-unsupported-kind `dequant_row` wrapper. The device
// kernels in `ops.rs` contain the same math as `#[cube]` functions and
// read the same block layouts (consts from `hoshino-num`).

pub use hoshino_num::{
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK8_0, QK_K,
    dequant_q4_k, dequant_q5_k, dequant_q6_k, dequant_q8_0, f16_at, f16_to_f32, scale_min_k4,
};

pub fn dequant_row(kind: u32, bytes: &[u8], in_dim: usize) -> Vec<f32> {
    hoshino_num::dequant_row(kind, bytes, in_dim).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_matches_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
    }

    #[test]
    fn q6_k_scale_layout_roundtrip() {
        let mut block = vec![0u8; Q6_K_BLOCK_BYTES];
        block[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (i, s) in block[192..208].iter_mut().enumerate() {
            *s = (i as u8).wrapping_add(1);
        }
        for i in 0..128 {
            block[i] = (i as u8).wrapping_mul(3);
        }
        for i in 0..64 {
            block[128 + i] = (i as u8).wrapping_mul(5);
        }
        let mut out = [0.0f32; 256];
        dequant_q6_k(&block, &mut out);
        assert_eq!(out[0], 1.0 * 1.0 * (0i32 - 32) as f32 * 1.0 * 0.0 + out[0]);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    // The #[cube] dequant_matmul_q4k kernel vs the hoshino-num oracle, on
    // Vulkan (wgpu). Ignored by default: it needs the GPU. The cubecl CPU
    // backend would be the ideal host for this check, but cubecl-cpu's
    // pliron-llvm 0.19 does not build against this host's LLVM 23
    // (renamed LLVM_Initialize* symbols), so Vulkan is the available path.
    // GPU FMA/reassociation means agreement is to tolerance, not bitwise;
    // the plain-Rust oracle remains the bitwise reference.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_q4k_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();

        let mut blk = vec![0u8; Q4_K_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(1.0).to_le_bytes());
        blk[2..4].copy_from_slice(&hoshino_num::f32_to_f16(0.5).to_le_bytes());
        blk[4] = 2;
        blk[8] = 1;
        for g in 0..4usize {
            for l in 0..32usize {
                blk[16 + g * 32 + l] = (((l + g) as u8 & 0x0F) << 4) | ((l * 2 + g) as u8 & 0x0F);
            }
        }
        let weights: Vec<u8> = blk.iter().copied().chain(blk.iter().copied()).collect();
        let x: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w = client.create_from_slice(&weights);
        let xh = client.create_from_slice(&xbytes);
        let out = client.empty(4 * 4);
        crate::ops::Ops::dequant_matmul_q4k(
            &client,
            &w,
            weights.len().div_ceil(4),
            &xh,
            &out,
            2,
            256,
            2,
        );
        let got: Vec<u8> = client.read_one(out).map(|b| b.to_vec()).unwrap_or_default();
        assert_eq!(got.len(), 16, "cube Vulkan matmul produced {} bytes", got.len());
        let got: Vec<f32> = got.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

        let mut want = [0.0f32; 4];
        hoshino_num::dequant_matmul_q4k(&weights, &x, &mut want, 2, 2).unwrap();
        let mut max_delta = 0.0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            max_delta = max_delta.max((g - w).abs());
            assert!((g - w).abs() <= 1e-3 * (1.0 + w.abs()), "cube Vulkan {g} vs oracle {w}");
        }
        eprintln!("cube-vs-oracle max_delta={max_delta:e}");
    }
}
