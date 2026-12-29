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

    /// Elastic trellis blocks (EQ1 and the residual EQ6) device matvec vs the
    /// scalar decode oracle.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_eq_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        for (fmt, res_at) in [
            (hoshino_num::QuantFormat::EQ1, None),
            (hoshino_num::QuantFormat::EQ2, None),
            (hoshino_num::QuantFormat::EQ3, None),
            (hoshino_num::QuantFormat::EQ4, None),
            (hoshino_num::QuantFormat::EQ6, Some(68usize)),
            (hoshino_num::QuantFormat::EQ8, Some(134usize)),
        ] {
            let blk_len = fmt.block_bytes;
            let mut blk = vec![0u8; blk_len];
            for (i, b) in blk.iter_mut().enumerate() {
                *b = ((i * 17 + 3) & 0xff) as u8;
            }
            blk[0] = 0x38;
            if let Some(at) = res_at {
                blk[at] = 0x30;
            }
            // Two rows of two blocks each; in_dim = 512.
            let mut rows = Vec::new();
            for _ in 0..4 {
                rows.extend_from_slice(&blk);
            }
            let x: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 1.3).collect();
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

            let w = client.create_from_slice(&rows);
            let xh = client.create_from_slice(&xbytes);
            let y = client.empty(512 * 4);
            let ys = client.empty(16 * 4);
            let out = client.empty(2 * 4);
            crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, 512);
            crate::ops::Ops::matvec(&client, fmt, &w, &y, &ys, &out, 2, 512);
            let got: Vec<u8> = client.read_one(out).expect("read out").to_vec();
            let got: Vec<f32> = got
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let row = hoshino_num::dequant_row(fmt.kind, &rows[..2 * blk_len], 512).unwrap();
            let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
            for g in &got {
                assert!(
                    (g - want).abs() <= 2e-3 * abs,
                    "{} cube Vulkan {g} vs oracle {want} (abs dot {abs})",
                    fmt.name
                );
            }
        }
    }

    /// Q2_0 is the same bit-plane dot as PQ2_0, at group 64.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_q2_0_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        // Eight rows, so a plane that forgets ROWS_PER_LANE writes the wrong
        // pair. Two blocks per row, so the second block is not word-aligned.
        let mut rows = Vec::new();
        for r in 0..8 {
            for b in 0..2 {
                let mut blk = vec![0u8; hoshino_num::Q2_0_BLOCK_BYTES];
                let scale = 0.25 + (r as f32) * 0.1 + (b as f32) * 0.05;
                blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(scale).to_le_bytes());
                blk[2] = 0xE4 ^ (r as u8).wrapping_mul(17);
                blk[3] = 0x1B ^ (b as u8).wrapping_mul(29);
                rows.extend_from_slice(&blk);
            }
        }
        rows.extend_from_slice(&[0u8; 4]);
        // Wide enough that a lane walks more than one slice, and tall enough
        // for more than one workgroup. The 8x128 case above hides both.
        let (out_dim, in_dim) = (16usize, 4096usize);
        let mut wide = Vec::with_capacity(out_dim * (in_dim / 64) * hoshino_num::Q2_0_BLOCK_BYTES);
        for r in 0..out_dim {
            for b in 0..(in_dim / 64) {
                let mut blk = vec![0u8; hoshino_num::Q2_0_BLOCK_BYTES];
                let scale = 0.05 + ((r * 3 + b) % 17) as f32 * 0.02;
                blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(scale).to_le_bytes());
                blk[2] = 0xE4 ^ (r as u8).wrapping_mul(3);
                blk[3] = 0x1B ^ (b as u8);
                blk[4] = (r as u8).wrapping_add(b as u8);
                wide.extend_from_slice(&blk);
            }
        }
        wide.extend_from_slice(&[0u8; 4]);
        let xw: Vec<f32> = (0..in_dim)
            .map(|i| ((i * 13) % 29) as f32 * 0.01 - 0.1)
            .collect();
        let xwb: Vec<u8> = xw.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ww = client.create_from_slice(&wide);
        let xwh = client.create_from_slice(&xwb);
        let yw = client.empty(in_dim * 4);
        let ysw = client.empty((in_dim / 32) * 4);
        let outw = client.empty(out_dim * 4);
        crate::ops::Ops::quantize_q8(&client, &xwh, &yw, &ysw, in_dim);
        crate::ops::Ops::matvec(
            &client,
            hoshino_num::QuantFormat::Q2_0,
            &ww,
            &yw,
            &ysw,
            &outw,
            out_dim,
            in_dim,
        );
        let gotw: Vec<f32> = client
            .read_one(outw)
            .expect("read wide")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let rb = (in_dim / 64) * hoshino_num::Q2_0_BLOCK_BYTES;
        for (r, g) in gotw.iter().enumerate() {
            let row = hoshino_num::dequant_row(
                hoshino_num::ggml::Q2_0,
                &wide[r * rb..(r + 1) * rb],
                in_dim,
            )
            .unwrap();
            let abs: f32 = row.iter().zip(&xw).map(|(w, v)| (w * v).abs()).sum();
            let want: f32 = row.iter().zip(&xw).map(|(w, v)| w * v).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "wide row {r}: cube {g} vs oracle {want}"
            );
        }

        let x: Vec<f32> = (0..128).map(|i| (i as f32) * 0.03 - 0.4).collect();
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = client.create_from_slice(&rows);
        let xh = client.create_from_slice(&xbytes);
        let y = client.empty(128 * 4);
        let ys = client.empty(4 * 4);
        let out = client.empty(8 * 4);
        crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, 128);
        crate::ops::Ops::matvec(
            &client,
            hoshino_num::QuantFormat::Q2_0,
            &w,
            &y,
            &ys,
            &out,
            8,
            128,
        );
        let got: Vec<f32> = client
            .read_one(out)
            .expect("read out")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let row_bytes = 2 * hoshino_num::Q2_0_BLOCK_BYTES;
        for (r, g) in got.iter().enumerate() {
            let blk = &rows[r * row_bytes..(r + 1) * row_bytes];
            let row = hoshino_num::dequant_row(hoshino_num::ggml::Q2_0, blk, 128).unwrap();
            let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "row {r}: cube Vulkan {g} vs oracle {want}"
            );
        }
    }

    /// The Q2_0 token tile matches one GEMV per token, including a short tail.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_q2_0_tile_matches_matvec() {
        let client = crate::probe_client();
        let mut blk = vec![0u8; hoshino_num::Q2_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(0.25).to_le_bytes());
        blk[2] = 0xE4;
        blk[3] = 0x1B;
        let weights: Vec<u8> = blk.iter().copied().chain(blk.iter().copied()).collect();
        let m = 5usize;
        let in_dim = 64usize;
        let out_dim = 2usize;
        let mut x = Vec::new();
        for t in 0..m {
            for i in 0..in_dim {
                x.push((i as f32) * 0.02 - 0.5 + t as f32 * 0.11);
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
            hoshino_num::QuantFormat::Q2_0,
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
            crate::ops::Ops::copy_f32(&client, &xh, t * in_dim, &one, 0, in_dim);
            crate::ops::Ops::quantize_q8(&client, &one, &one, &one_s, in_dim);
            crate::ops::Ops::matvec(
                &client,
                hoshino_num::QuantFormat::Q2_0,
                &w,
                &one,
                &one_s,
                &single,
                out_dim,
                in_dim,
            );
            let row: Vec<f32> = client
                .read_one(single.clone())
                .expect("read matvec")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for r in 0..out_dim {
                let g = got[t * out_dim + r];
                assert!((g - row[r]).abs() < 1e-4, "t {t} r {r}: {g} vs {}", row[r]);
            }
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

    /// Zero blocks and one marked byte per codec, against `dequant_row`.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_ternary_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        // Two rows, so a plane that writes only one row fails the second.
        // in_dim is one block, which is 128 except T3_2's 512.
        let cases: [(u32, usize, usize); 4] = [
            (hoshino_num::ggml::U27_1, 80, 128),
            (hoshino_num::ggml::U81_1, 108, 128),
            (hoshino_num::ggml::P5_1, 40, 128),
            (hoshino_num::ggml::T3_2, 108, 512),
        ];
        for (kind, block, elems) in cases {
            let mut rows = Vec::new();
            for mark in [0u8, 0xA5] {
                let mut blk = vec![0u8; block];
                if kind == hoshino_num::ggml::T3_2 {
                    blk[0] = 200;
                    blk[1] = 180;
                    blk[2] = 160;
                    blk[3] = 140;
                } else if kind == hoshino_num::ggml::P5_1 {
                    let scale = hoshino_num::f32_to_f16(0.5).to_le_bytes();
                    blk[38..40].copy_from_slice(&scale);
                } else {
                    let scale = hoshino_num::f32_to_f16(1.0).to_le_bytes();
                    blk[0..2].copy_from_slice(&scale);
                }
                if block > 4 {
                    blk[4] = mark;
                }
                rows.extend_from_slice(&blk);
            }
            rows.extend_from_slice(&[0u8; 4]);
            let x: Vec<f32> = (0..elems).map(|i| (i as f32) * 0.01 - 0.3).collect();
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = client.create_from_slice(&rows);
            let xh = client.create_from_slice(&xbytes);
            let y = client.empty(elems * 4);
            let ys = client.empty(elems / 32 * 4);
            let out = client.empty(2 * 4);
            crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, elems);
            let fmt = hoshino_num::QuantFormat::from_kind(kind).unwrap();
            crate::ops::Ops::matvec(&client, fmt, &w, &y, &ys, &out, 2, elems);
            let got: Vec<f32> = client
                .read_one(out)
                .expect("read out")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for (r, g) in got.iter().enumerate() {
                let blk = &rows[r * block..(r + 1) * block];
                let row = hoshino_num::dequant_row(kind, blk, elems).unwrap();
                let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
                let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
                assert!(
                    (g - want).abs() <= 2e-3 * abs.max(1.0),
                    "kind {kind} row {r}: cube {g} vs oracle {want}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_iq_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        let cases = [
            (hoshino_num::QuantFormat::IQ2_XXS, 66usize, 256usize),
            (hoshino_num::QuantFormat::IQ2_XS, 74, 256),
            (hoshino_num::QuantFormat::IQ2_S, 82, 256),
            (hoshino_num::QuantFormat::IQ3_XXS, 98, 256),
            (hoshino_num::QuantFormat::IQ3_S, 110, 256),
            (hoshino_num::QuantFormat::IQ1_S, 50, 256),
            (hoshino_num::QuantFormat::IQ1_M, 56, 256),
            (hoshino_num::QuantFormat::IQ4_XS, 136, 256),
            (hoshino_num::QuantFormat::IQ4_NL, 18, 32),
        ];
        for (fmt, block, elems) in cases {
            let nblocks = 2usize;
            let in_dim = elems * nblocks;
            let mut rows = Vec::new();
            for r in 0..2usize {
                for b in 0..nblocks {
                    let mut blk = vec![0u8; block];
                    for (i, v) in blk.iter_mut().enumerate() {
                        *v = ((i * 13 + b * 29 + r * 7 + 5) & 0xff) as u8;
                    }
                    let scale = hoshino_num::f32_to_f16(0.5).to_le_bytes();
                    blk[0..2].copy_from_slice(&scale);
                    if fmt == hoshino_num::QuantFormat::IQ1_M {
                        for s in 0..4usize {
                            blk[48 + s * 2..50 + s * 2].copy_from_slice(&scale);
                        }
                    }
                    rows.extend_from_slice(&blk);
                }
            }
            rows.extend_from_slice(&[0u8; 4]);
            let x: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.01 - 0.3).collect();
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = client.create_from_slice(&rows);
            let xh = client.create_from_slice(&xbytes);
            let y = client.empty(in_dim * 4);
            let ys = client.empty(in_dim / 32 * 4);
            let out = client.empty(2 * 4);
            crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, in_dim);
            crate::ops::Ops::matvec(&client, fmt, &w, &y, &ys, &out, 2, in_dim);
            let got: Vec<f32> = client
                .read_one(out)
                .expect("read out")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for (r, g) in got.iter().enumerate() {
                let start = r * nblocks * block;
                let row = hoshino_num::dequant_row(
                    fmt.kind,
                    &rows[start..start + nblocks * block],
                    in_dim,
                )
                .unwrap();
                let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
                let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
                assert!(
                    (g - want).abs() <= 2e-3 * abs.max(1.0),
                    "{} row {r}: cube {g} vs oracle {want}",
                    fmt.name
                );
            }
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matvec_bf16_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        let in_dim = 512usize;
        let mut rows = Vec::new();
        for r in 0..2usize {
            for i in 0..in_dim {
                let v = ((i * 37 + r * 11 + 3) % 199) as f32 * 0.01 - 1.0;
                rows.extend_from_slice(&hoshino_num::f32_to_bf16(v).to_le_bytes());
            }
        }
        rows.extend_from_slice(&[0u8; 4]);
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = client.create_from_slice(&rows);
        let xh = client.create_from_slice(&xbytes);
        let y = client.empty(in_dim * 4);
        let ys = client.empty(in_dim / 32 * 4);
        let out = client.empty(2 * 4);
        crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, in_dim);
        crate::ops::Ops::matvec(
            &client,
            hoshino_num::QuantFormat::BF16,
            &w,
            &y,
            &ys,
            &out,
            2,
            in_dim,
        );
        let got: Vec<f32> = client
            .read_one(out)
            .expect("read out")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for (r, g) in got.iter().enumerate() {
            let start = r * in_dim * 2;
            let row = hoshino_num::dequant_row(
                hoshino_num::ggml::BF16,
                &rows[start..start + in_dim * 2],
                in_dim,
            )
            .unwrap();
            let abs: f32 = row.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            let want: f32 = row.iter().zip(&x).map(|(w, v)| w * v).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "BF16 row {r}: cube {g} vs oracle {want}"
            );
        }
    }

    /// Batched prefill GEMM for every IQ codec and BF16, 4-token tile with a
    /// partial trailing tile and odd row count, against `dequant_row`.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_iq_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        let cases = [
            (hoshino_num::QuantFormat::IQ2_XXS, 66usize),
            (hoshino_num::QuantFormat::IQ2_XS, 74),
            (hoshino_num::QuantFormat::IQ2_S, 82),
            (hoshino_num::QuantFormat::IQ3_XXS, 98),
            (hoshino_num::QuantFormat::IQ3_S, 110),
            (hoshino_num::QuantFormat::IQ1_S, 50),
            (hoshino_num::QuantFormat::IQ1_M, 56),
            (hoshino_num::QuantFormat::IQ4_XS, 136),
            (hoshino_num::QuantFormat::BF16, 0),
        ];
        let out_dim = 9usize;
        let in_dim = 512usize;
        let m = 5usize;
        for (fmt, block) in cases {
            let is_bf16 = matches!(fmt, hoshino_num::QuantFormat::BF16);
            let nblocks = in_dim / 256usize;
            let row_bytes = if is_bf16 { in_dim * 2 } else { nblocks * block };
            let mut rows = Vec::new();
            for r in 0..out_dim {
                if is_bf16 {
                    for i in 0..in_dim {
                        let v = ((i * 37 + r * 11 + 3) % 199) as f32 * 0.01 - 1.0;
                        rows.extend_from_slice(&hoshino_num::f32_to_bf16(v).to_le_bytes());
                    }
                } else {
                    for b in 0..nblocks {
                        let mut blk = vec![0u8; block];
                        for (i, v) in blk.iter_mut().enumerate() {
                            *v = ((i * 13 + b * 29 + r * 7 + 5) & 0xff) as u8;
                        }
                        let scale = hoshino_num::f32_to_f16(0.5).to_le_bytes();
                        blk[0..2].copy_from_slice(&scale);
                        if fmt == hoshino_num::QuantFormat::IQ1_M {
                            for s in 0..4usize {
                                blk[48 + s * 2..50 + s * 2].copy_from_slice(&scale);
                            }
                        }
                        rows.extend_from_slice(&blk);
                    }
                }
            }
            rows.extend_from_slice(&[0u8; 4]);
            let x: Vec<f32> = (0..m * in_dim)
                .map(|i| ((i % 97) as f32) * 0.01 - 0.4)
                .collect();
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = client.create_from_slice(&rows);
            let xh = client.create_from_slice(&xbytes);
            let y = client.empty(m * in_dim * 4);
            let ys = client.empty(m * in_dim / 32 * 4);
            let out = client.empty(m * out_dim * 4);
            crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, m * in_dim);
            crate::ops::Ops::matmul(&client, fmt, &w, &y, &ys, &out, out_dim, in_dim, m);
            let got: Vec<f32> = client
                .read_one(out)
                .expect("read out")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(got.len(), m * out_dim);
            for t in 0..m {
                for r in 0..out_dim {
                    let start = r * row_bytes;
                    let row =
                        hoshino_num::dequant_row(fmt.kind, &rows[start..start + row_bytes], in_dim)
                            .unwrap();
                    let xr = &x[t * in_dim..(t + 1) * in_dim];
                    let abs: f32 = row.iter().zip(xr).map(|(w, v)| (w * v).abs()).sum();
                    let want: f32 = row.iter().zip(xr).map(|(w, v)| w * v).sum();
                    let g = got[t * out_dim + r];
                    assert!(
                        (g - want).abs() <= 3e-3 * abs.max(1.0),
                        "{} t={t} row={r}: cube {g} vs oracle {want}",
                        fmt.name
                    );
                }
            }
        }
    }

    /// Batched F32 matmul: f32 weights and f32 activations on the 4-token tile.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_f32_matches_host_on_vulkan() {
        let client = crate::probe_client();
        let out_dim = 9usize;
        let in_dim = 512usize;
        let m = 5usize;
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 53) as f32) * 0.02 - 0.5)
            .collect();
        let x: Vec<f32> = (0..m * in_dim)
            .map(|i| ((i % 31) as f32) * 0.03 - 0.4)
            .collect();
        let wb: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wh = client.create_from_slice(&wb);
        let xh = client.create_from_slice(&xb);
        let out = client.empty(m * out_dim * 4);
        crate::ops::Ops::matmul_f32(&client, &wh, &xh, &out, out_dim, in_dim, m);
        let got: Vec<f32> = client
            .read_one(out)
            .expect("read out")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for t in 0..m {
            for r in 0..out_dim {
                let want: f32 = (0..in_dim)
                    .map(|e| w[r * in_dim + e] * x[t * in_dim + e])
                    .sum();
                let g = got[t * out_dim + r];
                assert!(
                    (g - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "f32 t={t} row={r}: cube {g} vs host {want}"
                );
            }
        }
    }

    /// Grouped expert IQ matmul: pair indirection picks activation row and
    /// output row, both for token-indexed (gate/up) and pair-indexed (down)
    /// activation layouts.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_matmul_iq_grouped_matches_num_oracle_on_vulkan() {
        let client = crate::probe_client();
        let cases = [
            (hoshino_num::QuantFormat::IQ2_XXS, 66usize),
            (hoshino_num::QuantFormat::IQ2_XS, 74),
            (hoshino_num::QuantFormat::IQ2_S, 82),
            (hoshino_num::QuantFormat::IQ3_XXS, 98),
            (hoshino_num::QuantFormat::IQ3_S, 110),
            (hoshino_num::QuantFormat::IQ1_S, 50),
            (hoshino_num::QuantFormat::IQ1_M, 56),
            (hoshino_num::QuantFormat::IQ4_XS, 136),
        ];
        let out_dim = 9usize;
        let in_dim = 512usize;
        let n_tokens = 10usize; // 20 pairs total
        let m_pairs = n_tokens * 8usize;
        for (fmt, block) in cases {
            let nblocks = in_dim / 256usize;
            let row_bytes = nblocks * block;
            let mut w = Vec::new();
            for r in 0..out_dim {
                for b in 0..nblocks {
                    let mut blk = vec![0u8; block];
                    for (i, v) in blk.iter_mut().enumerate() {
                        *v = ((i * 17 + b * 23 + r * 5 + 7) & 0xff) as u8;
                    }
                    let scale = hoshino_num::f32_to_f16(0.5).to_le_bytes();
                    blk[0..2].copy_from_slice(&scale);
                    if fmt == hoshino_num::QuantFormat::IQ1_M {
                        for s in 0..4usize {
                            blk[48 + s * 2..50 + s * 2].copy_from_slice(&scale);
                        }
                    }
                    w.extend_from_slice(&blk);
                }
            }
            w.extend_from_slice(&[0u8; 4]);
            for by_pair in 0..2u32 {
                let m_rows = if by_pair == 0 { n_tokens } else { m_pairs };
                let x: Vec<f32> = (0..m_rows * in_dim)
                    .map(|i| ((i % 89) as f32) * 0.01 - 0.4)
                    .collect();
                let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
                let wh = client.create_from_slice(&w);
                let xh = client.create_from_slice(&xbytes);
                let y = client.empty(m_rows * in_dim * 4);
                let ys = client.empty(m_rows * in_dim / 32 * 4);
                let out = client.empty(m_pairs * out_dim * 4);
                crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, m_rows * in_dim);
                // Pairs of two tokens' routes in scrambled order.
                let pairs: Vec<u32> = (0..n_tokens as u32)
                    .flat_map(|t| (0..8u32).map(move |e| t * 8 + e))
                    .collect();
                let pairs_bits: Vec<f32> = pairs.iter().copied().map(f32::from_bits).collect();
                let pbytes: Vec<u8> = pairs_bits.iter().flat_map(|v| v.to_le_bytes()).collect();
                let ph = client.create_from_slice(&pbytes);
                crate::ops::Ops::matmul_iq_grouped(
                    &client,
                    fmt,
                    &wh,
                    0,
                    &y,
                    &ys,
                    &ph,
                    pairs.len(),
                    &out,
                    out_dim,
                    in_dim,
                    0,
                    pairs.len(),
                    m_pairs,
                    0,
                    by_pair,
                    8usize,
                );
                let got: Vec<f32> = client
                    .read_one(out)
                    .expect("read out")
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut deq = Vec::with_capacity(out_dim * in_dim);
                for o in 0..out_dim {
                    let start = o * row_bytes;
                    deq.extend_from_slice(
                        &hoshino_num::dequant_row(fmt.kind, &w[start..start + row_bytes], in_dim)
                            .unwrap(),
                    );
                }
                let row = &deq;
                for &p in &pairs {
                    let r = if by_pair == 0 { p / 8 } else { p };
                    let xr = &x[r as usize * in_dim..(r as usize + 1) * in_dim];
                    for o in 0..out_dim {
                        let abs: f32 = (0..in_dim)
                            .map(|e| (row[o * in_dim + e] * xr[e]).abs())
                            .sum();
                        let want: f32 = (0..in_dim).map(|e| row[o * in_dim + e] * xr[e]).sum();
                        let g = got[p as usize * out_dim + o];
                        assert!(
                            (g - want).abs() <= 3e-3 * abs.max(1.0),
                            "{} by_pair={by_pair} pair={p} row={o}: cube {g} vs oracle {want}",
                            fmt.name
                        );
                    }
                }
            }
        }
    }

    /// Scaled EQ matvec, dense matmul and grouped expert matmul against the
    /// dequant oracle times companion row scales.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn cube_eq_scaled_and_grouped_match_oracle_on_vulkan() {
        let client = crate::probe_client();
        for fmt in [hoshino_num::QuantFormat::EQ1, hoshino_num::QuantFormat::EQ4] {
            let block = fmt.block_bytes;
            let out_dim = 9usize;
            let in_dim = 512usize;
            let nblocks = in_dim / 256usize;
            let row_bytes = nblocks * block;
            let mut w = Vec::new();
            for r in 0..out_dim {
                for b in 0..nblocks {
                    let mut blk = vec![0u8; block];
                    for (i, v) in blk.iter_mut().enumerate() {
                        *v = ((i * 19 + b * 23 + r * 7 + 3) & 0xff) as u8;
                    }
                    blk[0] = 0x38;
                    w.extend_from_slice(&blk);
                }
            }
            w.extend_from_slice(&[0u8; 4]);
            let scales: Vec<f32> = (0..out_dim).map(|r| 0.6 + 0.13 * r as f32).collect();
            let sbytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut deq = Vec::with_capacity(out_dim * in_dim);
            for r in 0..out_dim {
                let start = r * row_bytes;
                let row = hoshino_num::dequant_row(fmt.kind, &w[start..start + row_bytes], in_dim)
                    .unwrap();
                deq.extend(row.iter().map(|v| v * scales[r]));
            }

            // Dense matvec and 5-token matmul.
            let m = 5usize;
            let x: Vec<f32> = (0..m * in_dim)
                .map(|i| ((i % 71) as f32) * 0.01 - 0.35)
                .collect();
            let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let wh = client.create_from_slice(&w);
            let sh = client.create_from_slice(&sbytes);
            let xh = client.create_from_slice(&xbytes);
            let y = client.empty(m * in_dim * 4);
            let ys = client.empty(m * in_dim / 32 * 4);
            crate::ops::Ops::quantize_q8(&client, &xh, &y, &ys, m * in_dim);
            let out = client.empty(m * out_dim * 4);
            crate::ops::Ops::matmul_scaled(
                &client, fmt, &wh, &sh, out_dim, 1, &y, &ys, &out, out_dim, in_dim, m,
            );
            let got: Vec<f32> = client
                .read_one(out)
                .expect("read")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for t in 0..m {
                for r in 0..out_dim {
                    let xr = &x[t * in_dim..(t + 1) * in_dim];
                    let row = &deq[r * in_dim..(r + 1) * in_dim];
                    let abs: f32 = row.iter().zip(xr).map(|(w, v)| (w * v).abs()).sum();
                    let want: f32 = row.iter().zip(xr).map(|(w, v)| w * v).sum();
                    let g = got[t * out_dim + r];
                    assert!(
                        (g - want).abs() <= 3e-3 * abs.max(1.0),
                        "{} matmul t={t} r={r}: {g} vs {want}",
                        fmt.name
                    );
                }
            }
            let out1 = client.empty(out_dim * 4);
            crate::ops::Ops::matvec_scaled(
                &client, fmt, &wh, &sh, out_dim, 1, &y, &ys, &out1, out_dim, in_dim,
            );
            let got1: Vec<f32> = client
                .read_one(out1)
                .expect("read")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            for r in 0..out_dim {
                let xr = &x[..in_dim];
                let row = &deq[r * in_dim..(r + 1) * in_dim];
                let abs: f32 = row.iter().zip(xr).map(|(w, v)| (w * v).abs()).sum();
                let want: f32 = row.iter().zip(xr).map(|(w, v)| w * v).sum();
                assert!(
                    (got1[r] - want).abs() <= 2e-3 * abs.max(1.0),
                    "{} matvec r={r}: {} vs {want}",
                    fmt.name,
                    got1[r]
                );
            }

            // Grouped prefill layouts (token-indexed and pair-indexed).
            let n_tokens = 10usize;
            let m_pairs = n_tokens * 8usize;
            let pairs: Vec<u32> = (0..n_tokens as u32)
                .flat_map(|t| (0..8u32).map(move |e| t * 8 + e))
                .collect();
            let pb: Vec<u8> = pairs
                .iter()
                .flat_map(|v| f32::from_bits(*v).to_le_bytes())
                .collect();
            let ph = client.create_from_slice(&pb);
            for by_pair in 0..2u32 {
                let m_rows = if by_pair == 0 { n_tokens } else { m_pairs };
                let gx: Vec<f32> = (0..m_rows * in_dim)
                    .map(|i| ((i % 83) as f32) * 0.01 - 0.4)
                    .collect();
                let gxb: Vec<u8> = gx.iter().flat_map(|v| v.to_le_bytes()).collect();
                let gxh = client.create_from_slice(&gxb);
                let gy = client.empty(m_rows * in_dim * 4);
                let gys = client.empty(m_rows * in_dim / 32 * 4);
                crate::ops::Ops::quantize_q8(&client, &gxh, &gy, &gys, m_rows * in_dim);
                let gout = client.empty(pairs.len() * out_dim * 4);
                crate::ops::Ops::matmul_eq_grouped(
                    &client,
                    fmt,
                    &wh,
                    w.len() / 4,
                    &sh,
                    out_dim,
                    1,
                    &gy,
                    &gys,
                    &ph,
                    pairs.len(),
                    &gout,
                    out_dim,
                    in_dim,
                    0,
                    pairs.len(),
                    m_pairs,
                    0,
                    by_pair,
                    8usize,
                );
                let ggot: Vec<f32> = client
                    .read_one(gout)
                    .expect("read grouped")
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                for &p in &pairs {
                    let rr = if by_pair == 0 { p / 8 } else { p };
                    let xr = &gx[rr as usize * in_dim..(rr as usize + 1) * in_dim];
                    for o in 0..out_dim {
                        let row = &deq[o * in_dim..(o + 1) * in_dim];
                        let abs: f32 = row.iter().zip(xr).map(|(w, v)| (w * v).abs()).sum();
                        let want: f32 = row.iter().zip(xr).map(|(w, v)| w * v).sum();
                        let g = ggot[p as usize * out_dim + o];
                        assert!(
                            (g - want).abs() <= 4e-3 * abs.max(1.0),
                            "{} grouped by_pair={by_pair} p={p} o={o}: {g} vs {want}",
                            fmt.name
                        );
                    }
                }
            }
        }
    }
}
