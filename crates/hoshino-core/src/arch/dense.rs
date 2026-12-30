//! Device copies of the dense weights, uploaded once and kept for the run.
//!
//! The packed bytes go to the device as they are stored: a Qwen4 trunk's
//! dense matrices are mostly ternary, so keeping them in f32 would spend
//! several gigabytes of VRAM that the routed-expert cache needs. The host
//! copy stays f32 for the reference path; only the device matvec reads the
//! packed form.

use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::{dequant_row, row_bytes};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

/// A dense weight matrix: f32 for the host reference, plus the packed bytes
/// when the device matvec can read them directly. The f32 rows are only
/// materialized when a host path reads them: a packed matrix runs from its
/// packed bytes on the device, and holding the f32 copy too cost ~6 GB of
/// host RAM that the page cache needed for the expert weights.
pub struct Dense {
    f32: OnceLock<Vec<f32>>,
    kind: u32,
    packed: Option<Vec<u8>>,
    /// Effective per-row scale (tensor scale × row scale) when companions are
    /// stored; empty for an unscaled matrix.
    scales: Vec<f32>,
    rows: usize,
    cols: usize,
}

/// Effective row scales of a dense matrix slice, empty when unscaled.
fn row_scales(
    file: &GgufFile,
    name: &str,
    row_off: usize,
    rows: usize,
) -> Result<Vec<f32>, String> {
    let (tensor_scale, row_scale) = crate::arch::scale::companions(file, name)?;
    if tensor_scale.is_empty() && row_scale.is_empty() {
        return Ok(Vec::new());
    }
    let t = match tensor_scale.as_slice() {
        [] => 1.0,
        [s] => *s,
        other => {
            return Err(format!(
                "{name} has {} tensor scales, a single matrix has one",
                other.len()
            ));
        }
    };
    if row_scale.is_empty() {
        return Ok(vec![t; rows]);
    }
    if row_off + rows > row_scale.len() {
        return Err(format!(
            "{name} has {} row scales, rows {row_off}..{} do not fit",
            row_scale.len(),
            row_off + rows
        ));
    }
    Ok((0..rows).map(|r| t * row_scale[row_off + r]).collect())
}

impl Dense {
    fn from_bytes(
        file: &GgufFile,
        name: &str,
        kind: u32,
        bytes: &[u8],
        row_off: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, String> {
        // Companion scales are applied on the host decode and are not part of
        // the packed codec, so a scaled matrix stays on the f32 device path.
        let supported = kind != 0 && kind != 1 && cols.is_multiple_of(32);
        let packed = supported.then(|| bytes.to_vec());
        let scales = if supported {
            row_scales(file, name, row_off, rows)?
        } else {
            Vec::new()
        };
        let f32 = OnceLock::new();
        if packed.is_none() {
            let mut f32_rows = dequant_row(kind, bytes, rows * cols)?;
            crate::arch::scale::finish(file, name, &mut f32_rows, row_off)?;
            let _ = f32.set(f32_rows);
        }
        Ok(Self {
            f32,
            kind: if supported { kind } else { 0 },
            packed,
            scales,
            rows,
            cols,
        })
    }

    /// The f32 rows, dequantized from the packed bytes the first time a host
    /// path asks for them.
    fn materialize(&self) -> &Vec<f32> {
        self.f32.get_or_init(|| match &self.packed {
            Some(bytes) => {
                let mut v =
                    dequant_row(self.kind, bytes, self.rows * self.cols).unwrap_or_default();
                if !self.scales.is_empty() {
                    for (r, row) in v.chunks_exact_mut(self.cols).enumerate() {
                        let m = self.scales[r];
                        if m != 1.0 {
                            for x in row {
                                *x *= m;
                            }
                        }
                    }
                }
                v
            }
            None => Vec::new(),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }

    pub fn truncate(&mut self, len: usize) {
        let _ = self.materialize();
        self.f32
            .get_mut()
            .expect("materialize just initialized the f32 rows")
            .truncate(len);
        if !self.scales.is_empty() && self.cols > 0 {
            self.scales.truncate(len / self.cols);
        }
    }
}

impl Deref for Dense {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.materialize()
    }
}

impl DerefMut for Dense {
    fn deref_mut(&mut self) -> &mut [f32] {
        self.materialize();
        self.f32
            .get_mut()
            .expect("materialize just initialized the f32 rows")
    }
}

impl From<Vec<f32>> for Dense {
    fn from(f32: Vec<f32>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(f32);
        Self {
            f32: cell,
            kind: 0,
            packed: None,
            scales: Vec::new(),
            rows: 0,
            cols: 0,
        }
    }
}

/// One dense matrix from the file, dequantized on the host and kept packed
/// for the device when its codec has a device matvec.
pub fn load(file: &GgufFile, name: &str, out_dim: usize, in_dim: usize) -> Result<Dense, String> {
    load_rows(file, name, 0, out_dim, in_dim)
}

/// `rows` rows of a packed tensor, starting at row `row_off`.
pub fn load_rows(
    file: &GgufFile,
    name: &str,
    row_off: usize,
    rows: usize,
    cols: usize,
) -> Result<Dense, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let rb = row_bytes(info.kind, cols)
        .ok_or_else(|| format!("kind {} cannot pack a {cols}-wide row of {name}", info.kind))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    let at = row_off * rb;
    let want = rows * rb;
    if bytes.len() < at + want {
        return Err(format!(
            "{name} has {} bytes, rows {row_off}..{} need {}",
            bytes.len(),
            row_off + rows,
            at + want
        ));
    }
    Dense::from_bytes(
        file,
        name,
        info.kind,
        &bytes[at..at + want],
        row_off,
        rows,
        cols,
    )
}

#[derive(Default)]
pub struct DenseCache {
    map: HashMap<(usize, usize, usize), backend::Tensor<1>>,
}

impl DenseCache {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
        }
    }

    pub fn get(&mut self, device: &burn::tensor::Device, w: &[f32]) -> backend::Tensor<1> {
        if w.is_empty() {
            return backend::upload_f32(device, w);
        }
        let key = (0, w.as_ptr() as usize, w.len());
        if let Some(t) = self.map.get(&key) {
            return t.clone();
        }
        let t = backend::upload_f32(device, w);
        self.map.insert(key, t.clone());
        t
    }

    fn weight(&mut self, device: &burn::tensor::Device, w: &Dense) -> backend::Tensor<1> {
        let Some(bytes) = &w.packed else {
            return self.get(device, &w[..]);
        };
        let key = (w.kind as usize, bytes.as_ptr() as usize, bytes.len());
        if let Some(t) = self.map.get(&key) {
            return t.clone();
        }
        let mut padded = bytes.clone();
        padded.extend_from_slice(&[0, 0, 0, 0]);
        let t = backend::upload_bytes(device, &padded);
        self.map.insert(key, t.clone());
        t
    }

    /// `out[r] = row r of w · x`, using the packed device codec when the
    /// matrix has one and the resident f32 copy otherwise.
    pub fn matvec(
        &mut self,
        device: &burn::tensor::Device,
        w: &Dense,
        x: &backend::Tensor<1>,
        ys_f32: &backend::Tensor<1>,
        out_dim: usize,
        in_dim: usize,
    ) -> backend::Tensor<1> {
        self.matvec_q(device, w, x, None, ys_f32, out_dim, in_dim)
    }

    /// Like [`Self::matvec`] but takes an already-quantized `(y, ys)` of `x`
    /// when several packed matrices read the same input (GDN's four
    /// projections, attention's q/k/v, MoE's router and shared expert): one
    /// quantize kernel per activation instead of one per matvec.
    pub fn matvec_q(
        &mut self,
        device: &burn::tensor::Device,
        w: &Dense,
        x: &backend::Tensor<1>,
        q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
        ys_f32: &backend::Tensor<1>,
        out_dim: usize,
        in_dim: usize,
    ) -> backend::Tensor<1> {
        let weights = self.weight(device, w);
        let out = backend::alloc_f32(device, out_dim);
        if w.packed.is_some() {
            match q8 {
                Some((y, ys)) => {
                    if w.scales.is_empty() {
                        backend::matvec(
                            w.kind,
                            weights,
                            y.clone(),
                            ys.clone(),
                            out,
                            out_dim,
                            in_dim,
                        )
                    } else {
                        let scale = self.get(device, &w.scales);
                        let scale_len = w.scales.len();
                        backend::matvec_scaled(
                            w.kind,
                            weights,
                            scale,
                            scale_len,
                            1,
                            y.clone(),
                            ys.clone(),
                            out,
                            out_dim,
                            in_dim,
                        )
                    }
                }
                None => {
                    let (y, ys) = q8_activation(device, x, in_dim);
                    if w.scales.is_empty() {
                        backend::matvec(w.kind, weights, y, ys, out, out_dim, in_dim)
                    } else {
                        let scale = self.get(device, &w.scales);
                        let scale_len = w.scales.len();
                        backend::matvec_scaled(
                            w.kind, weights, scale, scale_len, 1, y, ys, out, out_dim, in_dim,
                        )
                    }
                }
            }
        } else {
            backend::matvec(0, weights, x.clone(), ys_f32.clone(), out, out_dim, in_dim)
        }
    }
}

/// Quantize one activation for packed dense matvecs of the same input width.
pub fn q8_activation(
    device: &burn::tensor::Device,
    x: &backend::Tensor<1>,
    in_dim: usize,
) -> (backend::Tensor<1>, backend::Tensor<1>) {
    backend::quantize_q8(
        x.clone(),
        backend::alloc_f32(device, in_dim),
        backend::alloc_f32(device, in_dim / 32),
        in_dim,
    )
}

/// Quantize `n` token-major activations (a multiple of 32 elements) in one
/// launch. The flat scale layout matches the batch matmul kernels' per-token
/// `t * (in_dim / 32)` indexing because every row is a multiple of 32.
pub fn q8_activation_batch(
    device: &burn::tensor::Device,
    x: &backend::Tensor<1>,
    n: usize,
) -> (backend::Tensor<1>, backend::Tensor<1>) {
    backend::quantize_q8(
        x.clone(),
        backend::alloc_f32(device, n),
        backend::alloc_f32(device, n / 32),
        n,
    )
}

impl DenseCache {
    /// Batched form of [`Self::matvec_q`]: `out[t, r] = row r of w · x[t]` for
    /// `m` token-major activation rows. The packed device codec runs the
    /// 4-token tile; F32 weights take the f32-activation batch kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q(
        &mut self,
        device: &burn::tensor::Device,
        w: &Dense,
        x: &backend::Tensor<1>,
        q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
        out_dim: usize,
        in_dim: usize,
        m: usize,
    ) -> backend::Tensor<1> {
        let weights = self.weight(device, w);
        let out = backend::alloc_f32(device, out_dim * m);
        match &w.packed {
            Some(_) => {
                if matches!(
                    w.kind,
                    hoshino_num::ggml::EQ1
                        | hoshino_num::ggml::EQ2
                        | hoshino_num::ggml::EQ3
                        | hoshino_num::ggml::EQ4
                        | hoshino_num::ggml::EQ6
                        | hoshino_num::ggml::EQ8
                ) && hoshino_kernels::eq_fma_covers(out_dim, in_dim)
                {
                    let (scale, scale_len, scale_base1) = if w.scales.is_empty() {
                        (x.clone(), 1usize, 0usize)
                    } else {
                        (self.get(device, &w.scales), w.scales.len(), 1usize)
                    };
                    return backend::matmul_eq_fma(
                        w.kind,
                        weights,
                        scale,
                        scale_len,
                        scale_base1,
                        x.clone(),
                        out,
                        out_dim,
                        in_dim,
                        m,
                    );
                }
                let (y, ys) = match q8 {
                    Some((y, ys)) => (y.clone(), ys.clone()),
                    None => q8_activation_batch(device, x, in_dim * m),
                };
                if w.scales.is_empty()
                    && std::env::var("HOSHINO_MM_LDS").is_ok()
                    && hoshino_kernels::mm_lds_covers(w.kind, out_dim, in_dim)
                {
                    let words = w.packed.as_ref().map(|p| p.len() / 4).unwrap_or(0);
                    return backend::matmul_mm_lds(
                        w.kind, weights, words, y, ys, out, out_dim, in_dim, m,
                    );
                }
                if w.scales.is_empty() {
                    backend::matmul(w.kind, weights, y, ys, out, out_dim, in_dim, m)
                } else {
                    let scale = self.get(device, &w.scales);
                    let scale_len = w.scales.len();
                    backend::matmul_scaled(
                        w.kind, weights, scale, scale_len, 1, y, ys, out, out_dim, in_dim, m,
                    )
                }
            }
            None => backend::matmul_f32(weights, x.clone(), out, out_dim, in_dim, m),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Device packed/scaled dense matmul on real model weights vs the host
    /// materialized rows. Ignored; set EQ_MODEL_PATH to the EQ1 shard.
    #[test]
    #[ignore = "needs Vulkan GPU and EQ_MODEL_PATH"]
    fn model_dense_matmuls_match_host() {
        let path = std::env::var("EQ_MODEL_PATH").expect("EQ_MODEL_PATH required");
        let file = hoshino_gguf::open_gguf(std::path::Path::new(&path)).expect("open gguf");
        let device = backend::vulkan_device();
        let cases = [
            ("blk.0.hc_attn_up.weight", 0usize, 8192usize, 256usize),
            (
                "blk.0.hc_attn_down_inject.weight",
                0usize,
                256usize,
                8192usize,
            ),
            ("blk.0.attn_qkv_gate.weight", 0usize, 8192usize, 2048usize),
            ("blk.0.ssm_out.weight", 0usize, 2048usize, 4096usize),
            (
                "blk.0.hc_attn_down_inject.weight",
                256usize,
                4usize,
                8192usize,
            ),
        ];
        for (name, row_off, rows, cols) in cases {
            let w = load_rows(&file, name, row_off, rows, cols).expect("load dense");
            let host: Vec<f32> = w[..].to_vec();
            let mut cache = DenseCache::new();
            for m in [1usize, 3usize] {
                let x: Vec<f32> = (0..m * cols)
                    .map(|i| ((i * 31 % 101) as f32) * 0.01 - 0.4)
                    .collect();
                let x_t = backend::upload_f32(&device, &x);
                let out_t = cache.matmul_q(&device, &w, &x_t, None, rows, cols, m);
                let got = backend::read_f32(&out_t, rows * m).expect("read");
                for t in 0..m {
                    for r in 0..rows {
                        let want: f32 = (0..cols)
                            .map(|c| host[r * cols + c] * x[t * cols + c])
                            .sum();
                        let abs: f32 = (0..cols)
                            .map(|c| (host[r * cols + c] * x[t * cols + c]).abs())
                            .sum();
                        let g = got[t * rows + r];
                        assert!(
                            g.is_finite(),
                            "{name} row_off={row_off} m={m} t={t} r={r}: non-finite {g}"
                        );
                        assert!(
                            (g - want).abs() <= 3e-3 * abs.max(1.0),
                            "{name} row_off={row_off} m={m} t={t} r={r}: {g} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "needs Vulkan GPU and EQ_MODEL_PATH"]
    fn model_layer0_mix_and_gdn_are_finite() {
        use crate::arch::delta::{
            GateAct, GdnDevState, GdnState, GdnWeights, gdn_block, gdn_prefill,
        };
        use crate::arch::hc::{HcMix, mix, mix_tensor_batch};

        let path = std::env::var("EQ_MODEL_PATH").expect("EQ_MODEL_PATH required");
        let file = hoshino_gguf::open_gguf(std::path::Path::new(&path)).expect("open gguf");
        let device = backend::vulkan_device();
        let mut cache = DenseCache::new();

        let hc = HcMix::load_block(&file, 0, "attn", 4, 2048, 256, 1e-6).unwrap();
        let res: Vec<f32> = (0..8192)
            .map(|i| ((i * 13) % 97) as f32 / 97.0 - 0.5)
            .collect();
        let host = mix(&res, &hc).unwrap();
        assert!(
            host.dst.iter().all(|v| v.is_finite()),
            "host mix non-finite"
        );
        let res_t = backend::upload_f32(&device, &res);
        for _ in 0..2 {
            let (dst_t, inj_t) = mix_tensor_batch(&res_t, &hc, &mut cache, 1).unwrap();
            let dst = backend::read_f32(&dst_t, 2048).unwrap();
            assert!(
                dst.iter().all(|v| v.is_finite()),
                "device mix dst non-finite"
            );
            let max_diff = dst
                .iter()
                .zip(&host.dst)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 0.08, "device mix mismatch {max_diff}");
            if let Some(inj_t) = inj_t {
                let inj = backend::read_f32(&inj_t, 4).unwrap();
                assert!(
                    inj.iter().all(|v| v.is_finite()),
                    "device mix inject non-finite"
                );
            }
        }

        let mut w = GdnWeights::load(&file, 0).unwrap();
        w.eps = 1e-6;
        let x: Vec<f32> = (0..2048)
            .map(|i| ((i * 17) % 89) as f32 / 89.0 - 0.5)
            .collect();
        let mut host_st = GdnState::new(&w);
        let host_out = gdn_block(&x, &w, &mut host_st, 0, GateAct::Sigmoid).unwrap();
        assert!(
            host_out.y.iter().all(|v| v.is_finite()),
            "host gdn non-finite"
        );
        let x_t = backend::upload_f32(&device, &x);
        let mut dev_st = GdnState::new(&w);
        let mut dev = GdnDevState::new(&w);
        dev.from_host(&w, &dev_st).unwrap();
        let out_t = gdn_prefill(&x_t, &w, &mut dev, 0, 1, GateAct::Sigmoid, &mut cache).unwrap();
        let dev_out = backend::read_f32(&out_t, 2048).unwrap();
        dev_st = dev.to_host(&w).unwrap();
        let _ = dev_st;
        assert!(
            dev_out.iter().all(|v| v.is_finite()),
            "device gdn non-finite"
        );
        let max_diff = host_out
            .y
            .iter()
            .zip(&dev_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "gdn mismatch {max_diff}");
    }
}
