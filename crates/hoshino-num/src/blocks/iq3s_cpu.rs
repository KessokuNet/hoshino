//! IQ3_S expert matmul on the host, with int8 activations against int8 codes.
//!
//! Decoding a block costs more than the dot it feeds, so a row's codes are
//! decoded once into a 256-value buffer and reused against every token of the
//! batch — the same tiling the device kernel uses. The product is AVX2's
//! `maddubs`/`madd` pair (unsigned code times signed activation), which is what
//! a Zen-class core offers in place of a hardware int8 dot: 32 products per two
//! instructions.
//!
//! Codes are stored biased by 16 so `maddubs` sees an unsigned operand; the
//! bias is subtracted per group as `16 * sum(x)`.

use super::iq::iq3s_grid;
use crate::floats::f16_at;

/// Bytes per IQ3_S block.
pub const IQ3S_BLOCK_BYTES: usize = 110;
/// Values per IQ3_S block.
pub const IQ3S_BLOCK_VALUES: usize = 256;
/// Values per int8 activation group, which is also the scale granularity.
pub const Q8_GROUP: usize = 32;

/// Quantises `x` into int8 groups of 32 with one f32 scale each.
pub fn quantize_q8(x: &[f32], q: &mut [i8], d: &mut [f32]) {
    assert_eq!(x.len(), q.len());
    assert!(x.len() % Q8_GROUP == 0);
    assert_eq!(d.len(), x.len() / Q8_GROUP);
    for (g, (qc, dc)) in q.chunks_mut(Q8_GROUP).zip(d.iter_mut()).enumerate() {
        let src = &x[g * Q8_GROUP..(g + 1) * Q8_GROUP];
        let amax = src.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (dst, v) in qc.iter_mut().zip(src) {
            *dst = (*v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        *dc = scale;
    }
}

/// Decodes one block into 256 unsigned codes, each biased by 16.
fn decode_block(block: &[u8], codes: &mut [u8]) {
    let qs = &block[2..2 + 64];
    let qh = &block[66..74];
    let signs = &block[74..74 + 32];
    let mut qsi = 0usize;
    let mut signi = 0usize;
    let mut qhi = 0usize;
    for ib in (0..8usize).step_by(2) {
        for which in 0..2usize {
            let h = qh[qhi + which] as u32;
            for l in 0..4usize {
                let i1 = (qs[qsi + 2 * l] as u32 | ((h << (8 - 2 * l)) & 256)) as usize;
                let i2 = (qs[qsi + 2 * l + 1] as u32 | ((h << (7 - 2 * l)) & 256)) as usize;
                let g1 = iq3s_grid[i1];
                let g2 = iq3s_grid[i2];
                let mask = signs[signi + l];
                let base = (ib + which) * 32 + l * 8;
                for j in 0..4usize {
                    let c1 = ((g1 >> (8 * j)) & 0xff) as i32;
                    let c2 = ((g2 >> (8 * j)) & 0xff) as i32;
                    let s1 = if mask & (1 << j) != 0 { -1 } else { 1 };
                    let s2 = if mask & (1 << (4 + j)) != 0 { -1 } else { 1 };
                    codes[base + j] = (c1 * s1 + 16) as u8;
                    codes[base + 4 + j] = (c2 * s2 + 16) as u8;
                }
            }
            qsi += 8;
            signi += 4;
        }
        qhi += 2;
    }
}

/// Sums 32 code-times-activation products.
#[inline]
fn dot32(codes: &[u8], act: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the guard above proves AVX2, and both slices are 32 long.
            return unsafe { dot32_avx2(codes, act) };
        }
    }
    let mut sum = 0i32;
    for i in 0..Q8_GROUP {
        sum += codes[i] as i32 * act[i] as i32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot32_avx2(codes: &[u8], act: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let c = _mm256_loadu_si256(codes.as_ptr() as *const __m256i);
        let a = _mm256_loadu_si256(act.as_ptr() as *const __m256i);
        let pairs = _mm256_maddubs_epi16(c, a);
        let ones = _mm256_set1_epi16(1);
        let quads = _mm256_madd_epi16(pairs, ones);
        let lo = _mm256_castsi256_si128(quads);
        let hi = _mm256_extracti128_si256(quads, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_hadd_epi32(s, s);
        let s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    }
}

/// One row against every token, folding eight lanes per group and reducing
/// once per output instead of once per group.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn row_tokens_avx2(
    codes: &[u8],
    xq: &[i8],
    xd: &[f32],
    xsum: &[i32],
    db: &[f32],
    groups: usize,
    in_dim: usize,
    vals: &mut [f32],
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        for (t, val) in vals.iter_mut().enumerate() {
            let mut acc = _mm256_setzero_ps();
            let mut corr = 0f32;
            for s in 0..groups {
                let c = _mm256_loadu_si256(codes.as_ptr().add(s * Q8_GROUP) as *const __m256i);
                let a = _mm256_loadu_si256(
                    xq.as_ptr().add(t * in_dim + s * Q8_GROUP) as *const __m256i
                );
                let pairs = _mm256_maddubs_epi16(c, a);
                let quads = _mm256_madd_epi16(pairs, ones);
                let scale = db[s] * xd[t * groups + s];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(quads), _mm256_set1_ps(scale), acc);
                corr += 16.0 * xsum[t * groups + s] as f32 * scale;
            }
            let lo = _mm256_castps256_ps128(acc);
            let hi = _mm256_extractf128_ps(acc, 1);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_hadd_ps(s4, s4);
            let s1 = _mm_hadd_ps(s2, s2);
            *val = _mm_cvtss_f32(s1) - corr;
        }
    }
}

/// `out[t * out_dim + r] = sum_k w[r, k] * x[t, k]` for IQ3_S weights.
///
/// `w` is `out_dim` rows of `in_dim` values (`in_dim` a multiple of 256),
/// `xq`/`xd` are the quantised activations of `n_tokens` tokens, and `out` is
/// `n_tokens * out_dim`. Rows are split across rayon threads; each row decodes
/// its weights once and dots them against every token.
#[allow(clippy::too_many_arguments)]
pub fn matmul_iq3s_q8(
    w: &[u8],
    xq: &[i8],
    xd: &[f32],
    out: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_tokens: usize,
) -> Result<(), String> {
    if in_dim % IQ3S_BLOCK_VALUES != 0 {
        return Err(format!("IQ3_S matmul needs in_dim % 256, got {in_dim}"));
    }
    let blocks = in_dim / IQ3S_BLOCK_VALUES;
    let row_bytes = blocks * IQ3S_BLOCK_BYTES;
    if w.len() < out_dim * row_bytes {
        return Err(format!(
            "IQ3_S matmul needs {} weight bytes, has {}",
            out_dim * row_bytes,
            w.len()
        ));
    }
    if xq.len() < n_tokens * in_dim || xd.len() < n_tokens * blocks * 8 {
        return Err("IQ3_S matmul: activation buffer too small".into());
    }
    if out.len() < n_tokens * out_dim {
        return Err("IQ3_S matmul: output buffer too small".into());
    }

    let groups = blocks * 8;
    // The bias correction is per activation group, so it is shared by every row.
    let xsum: Vec<i32> = (0..n_tokens * groups)
        .map(|i| {
            let t = i / groups;
            let s = i % groups;
            xq[t * in_dim + s * Q8_GROUP..t * in_dim + (s + 1) * Q8_GROUP]
                .iter()
                .map(|v| *v as i32)
                .sum()
        })
        .collect();
    // Serial on purpose: callers hand one expert per rayon task, and a second
    // layer of nested parallelism costs more in scheduling than it buys.
    let mut codes = vec![0u8; blocks * IQ3S_BLOCK_VALUES];
    let mut db = vec![0f32; groups];
    let mut vals = vec![0f32; n_tokens];
    for r in 0..out_dim {
        let base = r * row_bytes;
        for b in 0..blocks {
            let at = base + b * IQ3S_BLOCK_BYTES;
            let block = &w[at..at + IQ3S_BLOCK_BYTES];
            decode_block(block, &mut codes[b * IQ3S_BLOCK_VALUES..]);
            let d = f16_at(block, 0);
            for s in 0..8usize {
                let nibble = block[106 + s / 2];
                let sh = if s % 2 == 0 {
                    nibble & 0x0f
                } else {
                    nibble >> 4
                };
                db[b * 8 + s] = d * (1.0 + 2.0 * sh as f32);
            }
        }
        vals.iter_mut().for_each(|v| *v = 0.0);
        let mut quick = false;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the guard above proves AVX2, and every slice passed
                // spans at least the groups it is indexed over.
                unsafe {
                    row_tokens_avx2(&codes, xq, xd, &xsum, &db, groups, in_dim, &mut vals);
                }
                quick = true;
            }
        }
        if !quick {
            for (t, val) in vals.iter_mut().enumerate() {
                let mut sum = 0f32;
                for s in 0..groups {
                    let act = &xq[t * in_dim + s * Q8_GROUP..t * in_dim + (s + 1) * Q8_GROUP];
                    let iv = dot32(&codes[s * Q8_GROUP..(s + 1) * Q8_GROUP], act)
                        - 16 * xsum[t * groups + s];
                    sum += iv as f32 * db[s] * xd[t * groups + s];
                }
                *val = sum;
            }
        }
        for (t, v) in vals.iter().enumerate() {
            out[t * out_dim + r] = *v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::iq::dequant_iq3_s;

    fn pseudo(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn iq3s_cpu_matches_the_dequantised_reference() {
        let rows = 3usize;
        let in_dim = 512usize;
        let tokens = 5usize;
        let blocks = in_dim / IQ3S_BLOCK_VALUES;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut w = vec![0u8; rows * blocks * IQ3S_BLOCK_BYTES];
        for chunk in w.chunks_mut(IQ3S_BLOCK_BYTES) {
            for byte in chunk.iter_mut() {
                *byte = pseudo(&mut seed) as u8;
            }
            // A finite f16 scale keeps the reference in range.
            let d = crate::floats::f32_to_f16(0.25).to_le_bytes();
            chunk[0] = d[0];
            chunk[1] = d[1];
        }
        let mut x = vec![0f32; tokens * in_dim];
        for v in x.iter_mut() {
            *v = (pseudo(&mut seed) % 2001) as f32 / 1000.0 - 1.0;
        }
        let mut xq = vec![0i8; x.len()];
        let mut xd = vec![0f32; tokens * blocks * 8];
        quantize_q8(&x, &mut xq, &mut xd);

        let mut got = vec![0f32; tokens * rows];
        matmul_iq3s_q8(&w, &xq, &xd, &mut got, rows, in_dim, tokens).expect("matmul");

        // Reference: dequantise, then a plain f32 dot.
        let mut deq = vec![0f32; rows * in_dim];
        for r in 0..rows {
            for b in 0..blocks {
                let at = (r * blocks + b) * IQ3S_BLOCK_BYTES;
                dequant_iq3_s(
                    &w[at..at + IQ3S_BLOCK_BYTES],
                    &mut deq[r * in_dim + b * 256..r * in_dim + (b + 1) * 256],
                );
            }
        }
        for t in 0..tokens {
            for r in 0..rows {
                let mut want = 0f32;
                for k in 0..in_dim {
                    let scale = xd[t * blocks * 8 + k / 32];
                    want += deq[r * in_dim + k] * (xq[t * in_dim + k] as f32 * scale);
                }
                let err = (got[t * rows + r] - want).abs();
                let tol = 1e-3 * want.abs().max(1.0);
                assert!(
                    err <= tol,
                    "token {t} row {r}: got {}, want {want} ({err} > {tol})",
                    got[t * rows + r]
                );
            }
        }
    }
}
