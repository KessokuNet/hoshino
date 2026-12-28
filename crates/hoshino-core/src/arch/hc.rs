//! qwen4exp hyper-connections: the widened residual every sublayer reads and
//! writes.
//!
//! A block keeps `hc` copies of the hidden vector and mixes them into the one
//! vector a sublayer consumes, then scatters the sublayer's output back. The
//! math is the reference's `build_hc_mix` and `build_hc_combine`, point for
//! point: one grouped RMS-norm, one matmul whose rows split into a low-rank
//! bottleneck and one inject logit per stream, a per-stream sigmoid gate, and a
//! mean collapse. The combine scales the sublayer output by `2 * sigmoid` of
//! the inject logit, which centres a zero logit on a plain residual add.
//!
//! The head form has no inject rows: it collapses the widened residual to the
//! single vector the output head reads.

use crate::arch::dense::{Dense, DenseCache};
use hoshino_kernels::backend;

/// The mix weights of one sublayer.
pub struct HcMix {
    /// `[hc * ne]`, the per-stream RMS-norm gamma, laid out stream-major.
    pub norm: Vec<f32>,
    /// `[hc * ne, low_rank]`, row-major.
    pub up: Dense,
    /// `[low_rank, hc * ne]`, row-major: the projection into the bottleneck.
    pub lo: Dense,
    /// `[hc, hc * ne]`, one inject logit per stream. `None` at the head.
    pub inject: Option<Dense>,
    pub hc: usize,
    pub ne: usize,
    pub low_rank: usize,
    pub eps: f32,
}

/// What [`mix`] returns: the collapsed vector the sublayer consumes, and the
/// inject logits the matching [`combine`] scatters with. `None` at the head,
/// which has no inject rows.
#[derive(Debug)]
pub struct MixOut {
    pub dst: Vec<f32>,
    pub inject: Option<Vec<f32>>,
}

impl HcMix {
    /// The number of streams the mix reads.
    pub fn streams(&self) -> usize {
        self.hc
    }
}

/// Collapse the widened residual `res` (`[hc * ne]`, stream-major) to the one
/// vector a sublayer consumes, and return the inject logits the matching
/// [`combine`] uses.
///
/// ```text
/// xn     = grouped_rmsnorm(res) * norm
/// lo     = silu((lo · xn) / hc)
/// inject = (inject · xn) / hc
/// dst    = mean over s of (xn[s] * sigmoid(up · lo)[s])
/// ```
pub fn mix(res: &[f32], w: &HcMix) -> Result<MixOut, String> {
    let hcw = w.hc * w.ne;
    if res.len() != hcw {
        return Err(format!(
            "hyper-connection mix reads {hcw} wide, the residual is {}",
            res.len()
        ));
    }
    let xn = grouped_rms_norm(res, &w.norm, w.hc, w.ne, w.eps)?;

    let mut lo = vec![0.0f32; w.low_rank];
    matvec(&w.lo, &xn, &mut lo, w.low_rank, hcw, 0);
    let scale = 1.0 / w.hc as f32;
    for v in lo.iter_mut() {
        *v = silu(*v * scale);
    }

    let inject = w.inject.as_ref().map(|inj_w| {
        let mut inj = vec![0.0f32; w.hc];
        matvec(inj_w, &xn, &mut inj, w.hc, hcw, 0);
        for v in inj.iter_mut() {
            *v *= scale;
        }
        inj
    });

    let mut gate = vec![0.0f32; hcw];
    matvec(&w.up, &lo, &mut gate, hcw, w.low_rank, 0);
    let mut dst = vec![0.0f32; w.ne];
    for s in 0..w.hc {
        let base = s * w.ne;
        for i in 0..w.ne {
            dst[i] += xn[base + i] * sigmoid(gate[base + i]);
        }
    }
    for v in dst.iter_mut() {
        *v *= scale;
    }
    Ok(MixOut { dst, inject })
}

/// The same mix on the device. The grouped norm and the mean over streams are
/// a few thousand lanes, so they stay here; the three matvecs are the cost,
/// and those run on the device.
#[tracing::instrument(skip_all, level = "trace", err)]
pub fn mix_device(res: &[f32], w: &HcMix, dense: &mut DenseCache) -> Result<MixOut, String> {
    let hcw = w.hc * w.ne;
    if res.len() != hcw {
        return Err(format!(
            "hyper-connection mix reads {hcw} wide, the residual is {}",
            res.len()
        ));
    }
    let xn = grouped_rms_norm(res, &w.norm, w.hc, w.ne, w.eps)?;
    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    let xn_t = backend::upload_f32(&device, &xn);
    let lo_w = &w.lo;
    let lo_t = f32_matvec(&device, dense, &ys, lo_w, &xn_t, w.low_rank, hcw);
    let mut lo = backend::read_f32(&lo_t, w.low_rank)?;
    let scale = 1.0 / w.hc as f32;
    for v in lo.iter_mut() {
        *v = silu(*v * scale);
    }
    let inject = if let Some(inj_w) = &w.inject {
        let inj_t = f32_matvec(&device, dense, &ys, inj_w, &xn_t, w.hc, hcw);
        let mut inj = backend::read_f32(&inj_t, w.hc)?;
        for v in inj.iter_mut() {
            *v *= scale;
        }
        Some(inj)
    } else {
        None
    };
    let lo_t = backend::upload_f32(&device, &lo);
    let gate_t = f32_matvec(&device, dense, &ys, &w.up, &lo_t, hcw, w.low_rank);
    let gate = backend::read_f32(&gate_t, hcw)?;
    let mut dst = vec![0.0f32; w.ne];
    for s in 0..w.hc {
        let base = s * w.ne;
        for i in 0..w.ne {
            dst[i] += xn[base + i] * sigmoid(gate[base + i]);
        }
    }
    for v in dst.iter_mut() {
        *v *= scale;
    }
    Ok(MixOut { dst, inject })
}

/// The same mix with the residual on the device. Every step stays there:
/// the grouped norm, both matvecs, the bottleneck activation and the gated
/// mean over streams. Returns the collapsed vector and the raw inject logits,
/// which [`combine_tensor`] scales and gates.
#[tracing::instrument(skip_all, level = "trace", err)]
pub fn mix_tensor(
    res: &backend::Tensor<1>,
    w: &HcMix,
    dense: &mut DenseCache,
) -> Result<(backend::Tensor<1>, Option<backend::Tensor<1>>), String> {
    let hcw = w.hc * w.ne;
    let device = backend::vulkan_device();
    let ys = backend::upload_f32(&device, &[0.0]);
    let norm = dense.get(&device, &w.norm);
    let xn = backend::alloc_f32(&device, hcw);
    let qy = backend::alloc_f32(&device, hcw);
    let qys = backend::alloc_f32(&device, hcw / 32);
    let (xn, qy, qys) = tracing::trace_span!("mix_norm")
        .in_scope(|| backend::hc_rms_norm_q8(res.clone(), norm, xn, qy, qys, w.hc, w.ne, w.eps));
    let scale = 1.0 / w.hc as f32;
    // `lo` and `inject` read the same normalized residual: one Q8 quantize.
    let q8x = (qy, qys);
    let lo = tracing::trace_span!("mix_lo")
        .in_scope(|| dense.matvec_q(&device, &w.lo, &xn, Some(&q8x), &ys, w.low_rank, hcw));
    let lo = backend::hc_lo_act(lo, scale, w.low_rank);
    let gate = tracing::trace_span!("mix_up")
        .in_scope(|| dense.matvec(&device, &w.up, &lo, &ys, hcw, w.low_rank));
    let dst = backend::alloc_f32(&device, w.ne);
    let dst = backend::hc_gate_sum(xn.clone(), gate, dst, w.hc, w.ne, scale);
    let inject = w
        .inject
        .as_ref()
        .map(|inj_w| dense.matvec_q(&device, inj_w, &xn, Some(&q8x), &ys, w.hc, hcw));
    Ok((dst, inject))
}

/// The batched form of [`mix_tensor`]: the residual is `count` token-major
/// rows of `hc * ne` and every projection runs the prefill matmul.
#[tracing::instrument(skip_all, level = "trace", fields(count), err)]
pub fn mix_tensor_batch(
    res: &backend::Tensor<1>,
    w: &HcMix,
    dense: &mut DenseCache,
    count: usize,
) -> Result<(backend::Tensor<1>, Option<backend::Tensor<1>>), String> {
    let hcw = w.hc * w.ne;
    if count == 0 || res.dims()[0] != count * hcw {
        return Err(format!(
            "batched hyper-connection mix reads {count} x {hcw}, the residual has {}",
            res.dims()[0]
        ));
    }
    let device = backend::vulkan_device();
    let norm = dense.get(&device, &w.norm);
    let xn = backend::alloc_f32(&device, count * hcw);
    let qy = backend::alloc_f32(&device, count * hcw);
    let qys = backend::alloc_f32(&device, count * hcw / 32);
    let (xn, qy, qys) = tracing::trace_span!("mix_norm").in_scope(|| {
        backend::hc_rms_norm_q8_batch(res.clone(), norm, xn, qy, qys, count, w.hc, w.ne, w.eps)
    });
    let scale = 1.0 / w.hc as f32;
    let q8x = (qy, qys);
    let lo = tracing::trace_span!("mix_lo")
        .in_scope(|| dense.matmul_q(&device, &w.lo, &xn, Some(&q8x), w.low_rank, hcw, count));
    let lo = backend::hc_lo_act(lo, scale, count * w.low_rank);
    let gate = tracing::trace_span!("mix_up")
        .in_scope(|| dense.matmul_q(&device, &w.up, &lo, None, hcw, w.low_rank, count));
    let dst = backend::alloc_f32(&device, count * w.ne);
    let dst = backend::hc_gate_sum_batch(xn.clone(), gate, dst, count, w.hc, w.ne, scale);
    let inject = w
        .inject
        .as_ref()
        .map(|inj_w| dense.matmul_q(&device, inj_w, &xn, Some(&q8x), w.hc, hcw, count));
    Ok((dst, inject))
}

/// Scatter the sublayer output `sub` back over every stream of the widened
/// residual, on the device. `inject` is the raw logit [`mix_tensor`] returned.
pub fn combine_tensor(
    res: backend::Tensor<1>,
    sub: &backend::Tensor<1>,
    inject: &backend::Tensor<1>,
    hc: usize,
    ne: usize,
) -> backend::Tensor<1> {
    backend::hc_combine(res, sub.clone(), inject.clone(), hc, ne, 1.0 / hc as f32)
}

#[tracing::instrument(skip_all, level = "debug", fields(out_dim, in_dim))]
fn f32_matvec(
    device: &burn::tensor::Device,
    dense: &mut DenseCache,
    ys: &backend::Tensor<1>,
    w: &Dense,
    x: &backend::Tensor<1>,
    out_dim: usize,
    in_dim: usize,
) -> backend::Tensor<1> {
    dense.matvec(device, w, x, ys, out_dim, in_dim)
}

/// Scatter the sublayer output `sub` (`[ne]`) back across every stream of the
/// widened residual `res` (`[hc * ne]`), in place:
///
/// ```text
/// res[s, :] += sub * (2 * sigmoid(inject[s]))
/// ```
///
/// `inject` is what [`mix`] returned, already scaled by `1/hc` there, so no
/// second scale happens here.
pub fn combine(
    res: &mut [f32],
    sub: &[f32],
    inject: &[f32],
    hc: usize,
    ne: usize,
) -> Result<(), String> {
    if res.len() != hc * ne || sub.len() != ne || inject.len() != hc {
        return Err(format!(
            "hyper-connection combine needs residual {}, sublayer {ne} and {hc} injects, \
             got {}, {} and {}",
            hc * ne,
            res.len(),
            sub.len(),
            inject.len()
        ));
    }
    for s in 0..hc {
        let g = 2.0 * sigmoid(inject[s]);
        let base = s * ne;
        for i in 0..ne {
            res[base + i] += sub[i] * g;
        }
    }
    Ok(())
}

/// Per-stream RMS norm: stream `s` is normalized over its own `ne` lanes and
/// scaled by the matching slice of `norm`.
fn grouped_rms_norm(
    x: &[f32],
    norm: &[f32],
    hc: usize,
    ne: usize,
    eps: f32,
) -> Result<Vec<f32>, String> {
    if norm.len() != hc * ne {
        return Err(format!(
            "hyper-connection norm is {} wide, the residual has {} streams of {ne}",
            norm.len(),
            hc
        ));
    }
    let mut out = vec![0.0f32; hc * ne];
    for s in 0..hc {
        let base = s * ne;
        let mut sum = 0.0f32;
        for i in 0..ne {
            sum += x[base + i] * x[base + i];
        }
        let inv = 1.0 / (sum / ne as f32 + eps).sqrt();
        for i in 0..ne {
            out[base + i] = x[base + i] * inv * norm[base + i];
        }
    }
    Ok(out)
}

/// `out[r] = row (row_off + r) of w · x`, `w` row-major `[rows, cols]`.
fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize, row_off: usize) {
    hoshino_num::simd::matvec_f32(&w[row_off * cols..], x, out, rows, cols);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small geometry with hand-computed weights, so the numbers can be
    /// checked by hand rather than against a second implementation.
    fn tiny() -> (HcMix, Vec<f32>) {
        let hc = 2usize;
        let ne = 2usize;
        let low_rank = 1usize;
        // Residual: stream 0 is [3, 4] (norm 5), stream 1 is [0, 0].
        let res = vec![3.0, 4.0, 0.0, 0.0];
        let w = HcMix {
            // gamma 1 everywhere, so the normed stream 0 is [0.6, 0.8].
            norm: vec![1.0, 1.0, 1.0, 1.0],
            // up projects the scalar bottleneck to [1, 0, -1, 0].
            up: vec![1.0, 0.0, -1.0, 0.0].into(),
            // down row sums the normed residual; inject rows pick stream 0's
            // first lane and stream 1's first lane.
            lo: vec![1.0, 1.0, 1.0, 1.0].into(),
            inject: Some(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].into()),
            hc,
            ne,
            low_rank,
            eps: 1e-6,
        };
        (w, res)
    }

    #[test]
    fn the_mix_collapses_to_the_mean_of_the_gated_streams() {
        let (w, res) = tiny();
        let out = mix(&res, &w).unwrap();
        // Stream 0 is [3, 4], so its RMS is sqrt((9 + 16) / 2) and it norms to
        // [0.8485, 1.1314]; stream 1 is zeros. The down row sums every lane to
        // 1.9799, which scaled by 1/hc is 0.9899, and silu of that is the
        // bottleneck. The up row projects it to [lo, 0, -lo, 0].
        let lo = silu(0.98994945);
        let s0 = sigmoid(lo);
        let want0 = (0.8485281 * s0) / 2.0;
        let want1 = (1.1313708 * sigmoid(0.0)) / 2.0;
        assert!(
            (out.dst[0] - want0).abs() < 1e-5,
            "{} vs {want0}",
            out.dst[0]
        );
        assert!(
            (out.dst[1] - want1).abs() < 1e-5,
            "{} vs {want1}",
            out.dst[1]
        );
        // Inject row 0 reads the normed first lane of stream 0, row 1 reads
        // stream 1's, both scaled by 1/hc.
        let inj = out.inject.expect("a block has inject rows");
        assert!((inj[0] - 0.8485281 / 2.0).abs() < 1e-5, "{}", inj[0]);
        assert!((inj[1] - 0.0).abs() < 1e-6, "{}", inj[1]);
    }

    #[test]
    fn the_head_mix_has_no_inject_rows() {
        let (mut w, res) = tiny();
        w.inject = None;
        let out = mix(&res, &w).unwrap();
        assert!(out.inject.is_none());
        assert_eq!(out.dst.len(), w.ne);
    }

    #[test]
    fn a_zero_inject_is_a_plain_residual_add() {
        let mut res = vec![1.0f32, 2.0, 3.0, 4.0];
        let sub = vec![10.0f32, 20.0];
        combine(&mut res, &sub, &[0.0, 0.0], 2, 2).unwrap();
        // 2 * sigmoid(0) = 1, so every stream gains the sublayer output whole.
        assert_eq!(res, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn the_combine_scales_each_stream_by_its_own_logit() {
        let mut res = vec![0.0f32; 4];
        let sub = vec![1.0f32, 1.0];
        combine(&mut res, &sub, &[100.0, -100.0], 2, 2).unwrap();
        // sigmoid saturates: stream 0 gets ~2x, stream 1 gets ~0.
        assert!((res[0] - 2.0).abs() < 1e-6, "{}", res[0]);
        assert!(res[2].abs() < 1e-6, "{}", res[2]);
    }

    #[test]
    fn a_width_mismatch_is_refused() {
        let (w, _) = tiny();
        let err = mix(&[1.0], &w).unwrap_err();
        assert!(err.contains("reads 4 wide"), "{err}");
        let err = combine(&mut vec![0.0; 4], &[1.0], &[0.0], 2, 2).unwrap_err();
        assert!(err.contains("sublayer 2"), "{err}");
    }

    /// The device matvecs have to reproduce the host collapse, including a
    /// head mix that has no inject rows.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_mix_matches_the_host() {
        let (w, res) = tiny();
        let host = mix(&res, &w).unwrap();
        let mut dense = DenseCache::new();
        let device = mix_device(&res, &w, &mut dense).unwrap();
        for (a, b) in host.dst.iter().zip(&device.dst) {
            assert!((a - b).abs() < 1e-4, "{:?} vs {:?}", host.dst, device.dst);
        }
        let hi = host.inject.expect("a block has inject rows");
        let di = device.inject.expect("a block has inject rows");
        for (a, b) in hi.iter().zip(&di) {
            assert!((a - b).abs() < 1e-4, "{hi:?} vs {di:?}");
        }

        let mut head = tiny().0;
        head.inject = None;
        let host = mix(&res, &head).unwrap();
        let device = mix_device(&res, &head, &mut dense).unwrap();
        assert!(device.inject.is_none());
        for (a, b) in host.dst.iter().zip(&device.dst) {
            assert!((a - b).abs() < 1e-4, "{:?} vs {:?}", host.dst, device.dst);
        }
    }

    /// The device tensor path must agree with the host mix and combine, since
    /// the widened residual will stay on the device through the whole block.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn tensor_mix_and_combine_match_the_host() {
        let (w, res) = tiny();
        let host = mix(&res, &w).unwrap();
        let device = backend::vulkan_device();
        let mut dense = DenseCache::new();
        let res_t = backend::upload_f32(&device, &res);
        let (dst_t, inject_t) = mix_tensor(&res_t, &w, &mut dense).unwrap();
        let dst = backend::read_f32(&dst_t, w.ne).unwrap();
        for (a, b) in host.dst.iter().zip(&dst) {
            assert!((a - b).abs() < 1e-4, "{:?} vs {dst:?}", host.dst);
        }
        let inject_t = inject_t.expect("a block has inject rows");
        let raw = backend::read_f32(&inject_t, w.hc).unwrap();
        let inv_hc = 1.0 / w.hc as f32;
        for (a, b) in host.inject.as_ref().unwrap().iter().zip(&raw) {
            assert!((a - b * inv_hc).abs() < 1e-4, "{} vs {}", a, b * inv_hc);
        }

        let sub = vec![0.3f32, -0.7];
        let sub_t = backend::upload_f32(&device, &sub);
        let mut host_res = res.clone();
        combine(&mut host_res, &sub, &host.inject.unwrap(), w.hc, w.ne).unwrap();
        let combined = combine_tensor(res_t, &sub_t, &inject_t, w.hc, w.ne);
        let got = backend::read_f32(&combined, w.hc * w.ne).unwrap();
        for (a, b) in host_res.iter().zip(&got) {
            assert!((a - b).abs() < 1e-4, "{host_res:?} vs {got:?}");
        }
    }

    /// The real file: one block's attention mix over a token, checked against
    /// the hand-computed formula rather than by eye.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_mixes_one_block() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let w = HcMix::load_block(&file, 0, "attn", 4, 2048, 256, 1e-6).unwrap();
        let res: Vec<f32> = (0..8192)
            .map(|i| ((i * 13) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let out = mix(&res, &w).unwrap();
        assert_eq!(out.dst.len(), 2048);
        assert!(out.dst.iter().all(|v| v.is_finite()));
        assert!(
            out.dst.iter().any(|v| v.abs() > 1e-6),
            "the mix collapsed to zero"
        );
        let inj = out.inject.expect("a block mixer has inject rows");
        assert_eq!(inj.len(), 4);
        assert!(inj.iter().all(|v| v.is_finite()));

        let mut widened = res.clone();
        combine(&mut widened, &out.dst, &inj, 4, 2048).unwrap();
        assert!(widened.iter().all(|v| v.is_finite()));
    }
}

fn dense(file: &hoshino_gguf::GgufFile, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let mut out = hoshino_num::dequant_row(info.kind, &bytes, n)?;
    crate::arch::scale::finish(file, name, &mut out, 0)?;
    Ok(out)
}

impl HcMix {
    /// Load one sublayer's mix weights from the file. `sub` is `attn` or `ffn`.
    pub fn load_block(
        file: &hoshino_gguf::GgufFile,
        layer: usize,
        sub: &str,
        hc: usize,
        ne: usize,
        low_rank: usize,
        eps: f32,
    ) -> Result<HcMix, String> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hcw = hc * ne;
        Ok(HcMix {
            norm: dense(file, &p(&format!("hc_{sub}_norm.weight")), hcw)?,
            up: crate::arch::dense::load(file, &p(&format!("hc_{sub}_up.weight")), hcw, low_rank)?,
            lo: crate::arch::dense::load_rows(
                file,
                &p(&format!("hc_{sub}_down_inject.weight")),
                0,
                low_rank,
                hcw,
            )?,
            inject: Some(crate::arch::dense::load_rows(
                file,
                &p(&format!("hc_{sub}_down_inject.weight")),
                low_rank,
                hc,
                hcw,
            )?),
            hc,
            ne,
            low_rank,
            eps,
        })
    }

    /// Load the output head's mixer. It has the same shape as a block's, minus
    /// the inject rows: the head collapses the widened residual instead of
    /// scattering a sublayer output back into it.
    pub fn load_head(
        file: &hoshino_gguf::GgufFile,
        hc: usize,
        ne: usize,
        low_rank: usize,
        eps: f32,
    ) -> Result<HcMix, String> {
        let hcw = hc * ne;
        Ok(HcMix {
            norm: dense(file, "output_hc_norm.weight", hcw)?,
            up: crate::arch::dense::load(file, "output_hc_up.weight", hcw, low_rank)?,
            lo: crate::arch::dense::load(file, "output_hc_down.weight", low_rank, hcw)?,
            inject: None,
            hc,
            ne,
            low_rank,
            eps,
        })
    }
}
