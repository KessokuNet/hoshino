//! Host-side SIMD kernels for dense f32 math.

/// `out[r] = row r of w · x`, with `w` row-major `[out_dim, in_dim]`.
///
/// Runtime-dispatched so the binary still runs on x86-64 without AVX2/FMA.
pub fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    assert!(x.len() >= in_dim);
    assert!(out.len() >= out_dim);
    assert!(w.len() >= out_dim * in_dim);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the feature check above proves AVX2 and FMA are available.
        unsafe { matvec_f32_avx2(w, x, out, out_dim, in_dim) };
        return;
    }
    matvec_f32_scalar(w, x, out, out_dim, in_dim);
}

/// [`matvec_f32`] with rows split across rayon threads for big matrices
/// (a from-PLE projection is 8192 x 2048 on the host).
pub fn matvec_f32_par(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    use rayon::prelude::*;
    assert!(x.len() >= in_dim);
    assert!(out.len() >= out_dim);
    assert!(w.len() >= out_dim * in_dim);
    if out_dim * in_dim < (1 << 20) {
        matvec_f32(w, x, out, out_dim, in_dim);
        return;
    }
    const CHUNK: usize = 64;
    out[..out_dim]
        .par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(c, o)| {
            let start = c * CHUNK;
            let rows = o.len();
            matvec_f32(
                &w[start * in_dim..(start + rows) * in_dim],
                x,
                o,
                rows,
                in_dim,
            );
        });
}

fn matvec_f32_scalar(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        out[r] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_f32_avx2(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    use std::arch::x86_64::*;
    for r in 0..out_dim {
        // SAFETY: the caller asserts `w.len() >= out_dim * in_dim`.
        let row = unsafe { w.get_unchecked(r * in_dim..(r + 1) * in_dim) };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= in_dim {
            // SAFETY: `i + 16 <= in_dim` and both slices have `in_dim` elements.
            let w0 = unsafe { _mm256_loadu_ps(row.as_ptr().add(i)) };
            let x0 = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
            let w1 = unsafe { _mm256_loadu_ps(row.as_ptr().add(i + 8)) };
            let x1 = unsafe { _mm256_loadu_ps(x.as_ptr().add(i + 8)) };
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            a1 = _mm256_fmadd_ps(w1, x1, a1);
            i += 16;
        }
        while i + 8 <= in_dim {
            let w0 = unsafe { _mm256_loadu_ps(row.as_ptr().add(i)) };
            let x0 = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
            a0 = _mm256_fmadd_ps(w0, x0, a0);
            i += 8;
        }
        let a = _mm256_add_ps(a0, a1);
        let lo = _mm256_castps256_ps128(a);
        let hi = _mm256_extractf128_ps(a, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        let mut acc = _mm_cvtss_f32(s);
        while i < in_dim {
            acc += row[i] * x[i];
            i += 1;
        }
        out[r] = acc;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let (out_dim, in_dim) = (7usize, 131usize);
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.031)
            .collect();
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.017)
            .collect();
        let mut scalar = vec![0.0f32; out_dim];
        let mut avx2 = vec![0.0f32; out_dim];
        matvec_f32_scalar(&w, &x, &mut scalar, out_dim, in_dim);
        unsafe { matvec_f32_avx2(&w, &x, &mut avx2, out_dim, in_dim) };
        for (a, b) in scalar.iter().zip(&avx2) {
            assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "{a} vs {b}");
        }
    }
}
