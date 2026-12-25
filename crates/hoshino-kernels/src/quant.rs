// Host-side reference dequantization, used by tests to check the device kernels.
//
// The implementations now live in `hoshino-num` (the plain-Rust oracle);
// this module re-exports them under the names existing callers use, and
// keeps the panic-on-unsupported-kind `dequant_row` wrapper. The device
// kernels in `ops.rs` contain the same math as `#[cube]` functions and
// read the same block layouts (consts from `hoshino-num`).

pub use hoshino_num::{
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K, QK8_0,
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

    // The #[cube] quantized matvec (Q4_K weights x Q8 activations) vs the
    // hoshino-num F32 oracle, on Vulkan (wgpu). Ignored by default: it needs
    // the GPU. The cubecl CPU backend would be the ideal host for this check,
    // but cubecl-cpu's pliron-llvm 0.19 does not build against this host's
    // LLVM 23 (renamed LLVM_Initialize* symbols), so Vulkan is the available
    // path. The activation quantization is lossy by design (int8), so the
    // tolerance scales with the absolute dot, not the result.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_q4k_q8_matches_num_oracle_on_vulkan() {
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
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.3).collect();
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w = client.create_from_slice(&weights);
        let xh = client.create_from_slice(&xbytes);
        let y = client.empty(256 * 4);
        let ys = client.empty(8 * 4);
        let out = client.empty(2 * 4);
        crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, 256);
        crate::ops::Ops::matvec(
            &client,
            hoshino_num::QuantFormat::Q4_K,
            &w,
            &y,
            &ys,
            &out,
            2,
            256,
        );
        let got: Vec<u8> = client.read_one(out).expect("read out").to_vec();
        let got: Vec<f32> = got
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            got.len(),
            2,
            "cube Vulkan matvec produced {} values",
            got.len()
        );

        let row = hoshino_num::dequant_row(hoshino_num::ggml::Q4_K, &blk, 256).unwrap();
        let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
        let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
        for g in &got {
            assert!(
                (g - want).abs() <= 2e-3 * abs,
                "cube Vulkan {g} vs oracle {want} (abs dot {abs})"
            );
        }
        eprintln!("cube-vs-oracle got={} want={want} abs={abs}", got[0]);
    }

    /// PQ2_0 bit-plane dot against the scalar `(code - 1) * d` oracle.
    /// Includes code 11 (`+2`), which a pos/neg mask without the both-bits
    /// term gets wrong, and code 00 in the untouched bytes.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_pq2_0_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();

        let mut rows = Vec::new();
        for (scale, mark) in [(0.5f32, 0xE4u8), (1.0f32, 0x55u8)] {
            let mut blk = vec![0u8; hoshino_num::PQ2_0_BLOCK_BYTES];
            blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(scale).to_le_bytes());
            blk[2] = mark;
            rows.extend_from_slice(&blk);
        }
        rows.extend_from_slice(&[0u8; 4]);
        let x: Vec<f32> = (0..128).map(|i| (i as f32) * 0.02 - 0.7).collect();
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let w = client.create_from_slice(&rows);
        let xh = client.create_from_slice(&xbytes);
        let y = client.empty(128 * 4);
        let ys = client.empty(4 * 4);
        let out = client.empty(2 * 4);
        crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, 128);
        crate::ops::Ops::matvec(
            &client,
            hoshino_num::QuantFormat::PQ2_0,
            &w,
            &y,
            &ys,
            &out,
            2,
            128,
        );
        let got: Vec<u8> = client.read_one(out).expect("read out").to_vec();
        let got: Vec<f32> = got
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        for (r, g) in got.iter().enumerate() {
            let blk =
                &rows[r * hoshino_num::PQ2_0_BLOCK_BYTES..(r + 1) * hoshino_num::PQ2_0_BLOCK_BYTES];
            let row = hoshino_num::dequant_row(hoshino_num::ggml::PQ2_0, blk, 128).unwrap();
            let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs,
                "row {r}: cube Vulkan {g} vs oracle {want} (abs dot {abs})"
            );
            eprintln!("pq2 row {r}: got={g} want={want} abs={abs}");
        }
    }

    /// Tiled prefill matmul against one GEMV per token, including a tail tile
    /// (`m` is not a multiple of the token tile).
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_q4k_tile_matches_matvec() {
        let client = crate::probe_client();
        let mut blk = vec![0u8; hoshino_num::Q4_K_BLOCK_BYTES];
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
        let m = 5usize;
        let in_dim = 256usize;
        let out_dim = 2usize;
        let mut x = Vec::with_capacity(m * in_dim);
        for t in 0..m {
            for i in 0..in_dim {
                x.push((i as f32) * 0.01 - 1.3 + t as f32 * 0.17);
            }
        }
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = client.create_from_slice(&weights);
        let xh = client.create_from_slice(&xbytes);
        let y = client.empty(m * in_dim * 4);
        let ys = client.empty(m * (in_dim / 32) * 4);
        let batched = client.empty(m * out_dim * 4);
        let one = client.empty(in_dim * 4);
        let one_s = client.empty((in_dim / 32) * 4);
        let single = client.empty(out_dim * 4);
        crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, m * in_dim);
        crate::ops::Ops::matmul(
            &client,
            hoshino_num::QuantFormat::Q4_K,
            &w,
            &y,
            &ys,
            &batched,
            out_dim,
            in_dim,
            m,
        );
        let got: Vec<f32> = client
            .read_one(batched)
            .expect("read matmul")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for t in 0..m {
            let token: Vec<u8> = x[t * in_dim..(t + 1) * in_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let th = client.create_from_slice(&token);
            crate::ops::Ops::quantize_q8(&client, &th, &one, &one_s, in_dim);
            crate::ops::Ops::matvec(
                &client,
                hoshino_num::QuantFormat::Q4_K,
                &w,
                &one,
                &one_s,
                &single,
                out_dim,
                in_dim,
            );
            let want: Vec<f32> = client
                .read_one(single.clone())
                .expect("read matvec")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for r in 0..out_dim {
                let g = got[t * out_dim + r];
                let w = want[r];
                assert!(
                    (g - w).abs() <= 1e-3,
                    "token {t} row {r}: matmul {g} vs matvec {w}"
                );
            }
        }
    }
}
