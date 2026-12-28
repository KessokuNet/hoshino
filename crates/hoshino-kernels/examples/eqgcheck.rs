//! Checks the all-experts EQ1 grouped prefill GEMM against host dots.

use hoshino_kernels::backend;

fn main() {
    let device = backend::vulkan_device();
    let out_dim = 2048usize;
    let in_dim = 512usize;
    let n_expert = 3usize;
    let block = 35usize;
    let nblocks = in_dim / 256usize;
    let slice_bytes = out_dim * nblocks * block;
    let mut w = Vec::with_capacity(slice_bytes * n_expert);
    for e in 0..n_expert {
        for r in 0..out_dim {
            for b in 0..nblocks {
                let mut blk = vec![0u8; block];
                for (i, v) in blk.iter_mut().enumerate() {
                    *v = ((i * 19 + b * 23 + r * 7 + e * 31 + 3) & 0xff) as u8;
                }
                blk[0] = 0x38;
                w.extend_from_slice(&blk);
            }
        }
    }
    w.extend_from_slice(&[0u8; 4]);
    let scales: Vec<f32> = (0..n_expert)
        .flat_map(|e| (0..out_dim).map(move |r| 0.5 + 0.01 * (r as f32) + 0.07 * (e as f32)))
        .collect();
    let mut deq = vec![0.0f32; n_expert * out_dim * in_dim];
    for e in 0..n_expert {
        for r in 0..out_dim {
            let start = e * slice_bytes + r * nblocks * block;
            let row = hoshino_num::dequant_row(10101, &w[start..start + nblocks * block], in_dim)
                .unwrap();
            let sc = scales[e * out_dim + r];
            for k in 0..in_dim {
                deq[(e * out_dim + r) * in_dim + k] = row[k] * sc;
            }
        }
    }

    // starts: expert 0 has 5 pairs, expert 1 has 17 pairs (crosses 16-token
    // tiles), expert 2 has 2 pairs.
    let starts = vec![0u32, 5, 22, 24];
    let pairs: Vec<u32> = vec![
        0, 3, 6, 9, 12, // expert 0
        1, 4, 7, 10, 13, 16, 19, 2, 5, 8, 11, 14, 17, 20, 23, 15, 18, // expert 1
        21, 22, // expert 2
    ];
    let m_pairs = pairs.len();
    let n_used = 2usize;
    let mut owner = vec![0usize; m_pairs];
    for e in 0..n_expert {
        for idx in starts[e] as usize..starts[e + 1] as usize {
            owner[pairs[idx] as usize] = e;
        }
    }
    let wt = backend::upload_bytes(&device, &w);
    let st = backend::upload_f32(&device, &scales);
    let pt = backend::upload_u32(&device, &pairs);
    let stt = backend::upload_u32(&device, &starts);

    for by_pair in 0..2u32 {
        let x_rows = if by_pair == 0 {
            m_pairs / n_used
        } else {
            m_pairs
        };
        let x: Vec<f32> = (0..x_rows * in_dim)
            .map(|i| ((i % 83) as f32) * 0.01 - 0.4)
            .collect();
        let xt = backend::upload_f32(&device, &x);
        let out = backend::alloc_f32(&device, m_pairs * out_dim);
        let out = backend::matmul_eq1_grouped_all(
            wt.clone(),
            st.clone(),
            xt,
            pt.clone(),
            stt.clone(),
            out,
            out_dim,
            in_dim,
            n_expert,
            slice_bytes,
            0,
            m_pairs,
            by_pair,
            n_used,
        );
        let got = backend::read_f32(&out, m_pairs * out_dim).unwrap();
        let mut seen = vec![0usize; n_expert];
        for p in 0..m_pairs {
            let e = owner[p];
            seen[e] += 1;
            let xr = if by_pair == 0 { p / n_used } else { p };
            let xrow = &x[xr * in_dim..(xr + 1) * in_dim];
            for r in 0..out_dim {
                let row = &deq[(e * out_dim + r) * in_dim..(e * out_dim + r + 1) * in_dim];
                let want: f32 = row.iter().zip(xrow).map(|(a, b)| a * b).sum();
                let abs: f32 = row.iter().zip(xrow).map(|(a, b)| (a * b).abs()).sum();
                let g = got[p * out_dim + r];
                assert!(
                    (g - want).abs() <= 4e-3 * abs.max(1.0),
                    "by_pair={by_pair} pair={p} expert={e} row={r}: {g} vs {want}"
                );
            }
        }
        assert!(seen.iter().all(|&c| c > 0));
    }

    // Detailed catch on first pair/row.
    println!("eq1 grouped fma matches host oracle");
    let _ = (out_dim, in_dim);
}
