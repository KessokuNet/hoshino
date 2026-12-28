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
    rows: usize,
    cols: usize,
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
        let (tensor_scale, row_scale) = crate::arch::scale::companions(file, name)?;
        let unscaled = tensor_scale.is_empty() && row_scale.is_empty();
        let supported = kind != 0 && kind != 1 && cols.is_multiple_of(32) && unscaled;
        let packed = supported.then(|| bytes.to_vec());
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
            rows,
            cols,
        })
    }

    /// The f32 rows, dequantized from the packed bytes the first time a host
    /// path asks for them.
    fn materialize(&self) -> &Vec<f32> {
        self.f32.get_or_init(|| match &self.packed {
            Some(bytes) => dequant_row(self.kind, bytes, self.rows * self.cols).unwrap_or_default(),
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
                    backend::matvec(w.kind, weights, y.clone(), ys.clone(), out, out_dim, in_dim)
                }
                None => {
                    let (y, ys) = q8_activation(device, x, in_dim);
                    backend::matvec(w.kind, weights, y, ys, out, out_dim, in_dim)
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
            Some(_) => match q8 {
                Some((y, ys)) => backend::matmul(
                    w.kind,
                    weights,
                    y.clone(),
                    ys.clone(),
                    out,
                    out_dim,
                    in_dim,
                    m,
                ),
                None => {
                    let (y, ys) = q8_activation_batch(device, x, in_dim * m);
                    backend::matmul(w.kind, weights, y, ys, out, out_dim, in_dim, m)
                }
            },
            None => backend::matmul_f32(weights, x.clone(), out, out_dim, in_dim, m),
        }
    }
}
