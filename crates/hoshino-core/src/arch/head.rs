//! `qwen4exp`'s output head: two codecs gathered into vocabulary order.
//!
//! The file does not store the head as one tensor. `output_lo.weight` (U27_1)
//! and `output_hi.weight` (U81_1) hold `207360 + 40960 = 248320` rows between
//! them, which is the vocabulary, but in an order `output_inv_perm` names: entry
//! `v` of that permutation is the stored row that produces vocabulary entry `v`.
//! Reading either codec from row zero without the permutation gives a fluent
//! model that answers in the wrong words, so the gather is done here, before the
//! first dot product, and never in the middle of the sum.
//!
//! Both halves stay packed. A row is dequantized when a vocabulary position that
//! lives in it is asked for, so nothing materializes a 1.7 GB f32 copy of a head
//! that is only ever dotted against one vector.

use hoshino_gguf::loader::GgufFile;
use hoshino_kernels::backend;
use hoshino_num::{dequant_row, row_bytes};

/// One half of the gathered head, still in its packed codec.
pub struct HeadHalf {
    pub bytes: Vec<u8>,
    pub kind: u32,
    pub rows: usize,
    pub row_bytes: usize,
    pub n_embd: usize,
    /// `<stem>.scale` when the file stores one, else 1.
    tensor_scale: f32,
    /// `<stem>.row_scale` in row order. Empty when the file has none.
    row_scale: Vec<f32>,
}

impl HeadHalf {
    fn load(file: &GgufFile, name: &str, n_embd: usize) -> Result<Self, String> {
        let info = file
            .tensor(name)
            .ok_or_else(|| format!("tensor {name} not found"))?;
        if info.shape.len() != 2 {
            return Err(format!(
                "{name} has shape {:?}, expected two dimensions",
                info.shape
            ));
        }
        if info.shape[0] as usize != n_embd {
            return Err(format!(
                "{name} is {} wide, the hidden state is {n_embd}",
                info.shape[0]
            ));
        }
        let rb = row_bytes(info.kind, n_embd).ok_or_else(|| {
            format!(
                "kind {} cannot pack a {n_embd}-wide row of {name}",
                info.kind
            )
        })?;
        let (tensor_scale, row_scale) = crate::arch::scale::companions(file, name)?;
        let tensor_scale = match tensor_scale.as_slice() {
            [] => 1.0,
            [s] => *s,
            other => {
                return Err(format!(
                    "{name} has {} tensor scales, the head is one matrix",
                    other.len()
                ));
            }
        };
        let rows = info.shape[1] as usize;
        if !row_scale.is_empty() && row_scale.len() != rows {
            return Err(format!(
                "{name} has {} row scales for {rows} rows",
                row_scale.len()
            ));
        }
        Ok(Self {
            bytes: file.read_tensor_bytes_at(info)?,
            kind: info.kind,
            rows,
            row_bytes: rb,
            n_embd,
            tensor_scale,
            row_scale,
        })
    }

    fn empty(n_embd: usize) -> Self {
        Self {
            bytes: Vec::new(),
            kind: 0,
            rows: 0,
            row_bytes: 0,
            n_embd,
            tensor_scale: 1.0,
            row_scale: Vec::new(),
        }
    }

    /// Row `r` of this half, dequantized. Only the row is touched, so a head
    /// that is 250k rows wide costs one row per logit asked for.
    pub fn row(&self, r: usize) -> Result<Vec<f32>, String> {
        if r >= self.rows {
            return Err(format!("row {r} of a {}-row half", self.rows));
        }
        let at = r * self.row_bytes;
        let mut row = dequant_row(self.kind, &self.bytes[at..at + self.row_bytes], self.n_embd)?;
        let rs = self.row_scale.get(r).copied().unwrap_or(1.0);
        let m = self.tensor_scale * rs;
        if m != 1.0 {
            for v in &mut row {
                *v *= m;
            }
        }
        Ok(row)
    }
}

/// The two halves plus the permutation that puts them in vocabulary order.
pub struct Head {
    pub lo: HeadHalf,
    pub hi: HeadHalf,
    /// `perm[v]` is the stored row that produces vocabulary entry `v`; rows at
    /// or past `lo.rows` live in the high half.
    pub perm: Vec<i32>,
    pub n_embd: usize,
}

impl Head {
    pub fn load(file: &GgufFile, n_embd: usize) -> Result<Self, String> {
        // Magnitude stores one `output.weight`. T-Qwen stores the gathered pair.
        if file.tensor("output.weight").is_some() && file.tensor("output_lo.weight").is_none() {
            let lo = HeadHalf::load(file, "output.weight", n_embd)?;
            let perm: Vec<i32> = (0..lo.rows as i32).collect();
            let head = Self {
                lo,
                hi: HeadHalf::empty(n_embd),
                perm,
                n_embd,
            };
            head.check()?;
            return Ok(head);
        }
        let lo = HeadHalf::load(file, "output_lo.weight", n_embd)?;
        let hi = HeadHalf::load(file, "output_hi.weight", n_embd)?;
        let info = file
            .tensor("output_inv_perm")
            .ok_or("tensor output_inv_perm not found")?;
        let raw = file.read_tensor_bytes_at(info)?;
        if raw.len() % 4 != 0 {
            return Err(format!(
                "output_inv_perm is {} bytes, not a whole number of i32",
                raw.len()
            ));
        }
        let perm: Vec<i32> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let head = Self {
            lo,
            hi,
            perm,
            n_embd,
        };
        head.check()?;
        Ok(head)
    }

    /// The permutation has to name every stored row exactly once: a duplicate
    /// would silently drop a word, a gap would make one unreachable.
    fn check(&self) -> Result<(), String> {
        let stored = self.lo.rows + self.hi.rows;
        if self.perm.len() != stored {
            return Err(format!(
                "output_inv_perm has {} entries for {stored} stored rows",
                self.perm.len()
            ));
        }
        let mut seen = vec![false; stored];
        for (v, &src) in self.perm.iter().enumerate() {
            if src < 0 || src as usize >= stored {
                return Err(format!(
                    "vocabulary entry {v} gathers row {src}, outside 0..{stored}"
                ));
            }
            if std::mem::replace(&mut seen[src as usize], true) {
                return Err(format!("row {src} is gathered twice (again at entry {v})"));
            }
        }
        Ok(())
    }

    /// Vocabulary size, i.e. the number of logits one token produces.
    pub fn n_vocab(&self) -> usize {
        self.perm.len()
    }

    /// The stored row behind vocabulary entry `v`, with the half it lives in.
    pub fn source(&self, v: usize) -> Result<(&HeadHalf, usize), String> {
        let src = *self
            .perm
            .get(v)
            .ok_or_else(|| format!("vocabulary entry {v} is outside 0..{}", self.n_vocab()))?;
        let src = src as usize;
        if src < self.lo.rows {
            Ok((&self.lo, src))
        } else {
            Ok((&self.hi, src - self.lo.rows))
        }
    }

    /// One vocabulary entry's logit: the gathered row dotted with `x`.
    pub fn logit(&self, x: &[f32], v: usize) -> Result<f32, String> {
        if x.len() != self.n_embd {
            return Err(format!(
                "head reads {}-wide rows, the hidden state is {}",
                self.n_embd,
                x.len()
            ));
        }
        let (half, row) = self.source(v)?;
        let w = half.row(row)?;
        let mut acc = 0.0f32;
        for i in 0..self.n_embd {
            acc += w[i] * x[i];
        }
        Ok(acc)
    }

    /// Every logit, in vocabulary order.
    pub fn logits(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.n_vocab()];
        for (v, slot) in out.iter_mut().enumerate() {
            *slot = self.logit(x, v)?;
        }
        Ok(out)
    }

    /// The head halves uploaded once, kept for the run.
    pub fn to_device(&self, device: &burn::tensor::Device) -> Result<DeviceHead, String> {
        let mut lo_bytes = self.lo.bytes.clone();
        lo_bytes.extend_from_slice(&[0, 0, 0, 0]);
        let lo = backend::upload_bytes(device, &lo_bytes);
        let hi = if self.hi.rows == 0 {
            backend::upload_bytes(device, &[0, 0, 0, 0])
        } else {
            let mut hi_bytes = self.hi.bytes.clone();
            hi_bytes.extend_from_slice(&[0, 0, 0, 0]);
            backend::upload_bytes(device, &hi_bytes)
        };
        let perm = backend::upload_u32(
            device,
            &self.perm.iter().map(|&p| p as u32).collect::<Vec<_>>(),
        );
        let mut scale = Vec::with_capacity(self.lo.rows + self.hi.rows);
        for r in 0..self.lo.rows {
            scale.push(scaled_by(&self.lo, r));
        }
        for r in 0..self.hi.rows {
            scale.push(scaled_by(&self.hi, r));
        }
        Ok(DeviceHead {
            lo,
            hi,
            perm,
            scale: backend::upload_f32(device, &scale),
            lo_rows: self.lo.rows,
            n_vocab: self.n_vocab(),
        })
    }

    /// Greedy next token with everything on the device: the two half matvecs,
    /// the vocabulary gather with per-row scales, and the argmax all run on
    /// the device, so only one token id crosses back instead of the entire
    /// vocabulary-sized logit vector.
    pub fn greedy_device(&self, x: &backend::Tensor<1>, dev: &DeviceHead) -> Result<u32, String> {
        if x.dims()[0] != self.n_embd {
            return Err(format!(
                "head reads {}-wide rows, the hidden state is {}",
                self.n_embd,
                x.dims()[0]
            ));
        }
        let device = backend::vulkan_device();
        let q8 = if self.lo.kind != 0 || self.hi.kind != 0 {
            Some(quantize(&device, x, self.n_embd)?)
        } else {
            None
        };
        let ys = backend::upload_f32(&device, &[0.0]);
        let lo = half_matvec_dev(&device, &self.lo, &dev.lo, x, &ys, q8.as_ref())?;
        let hi = if self.hi.rows == 0 {
            backend::alloc_f32(&device, 1)
        } else {
            half_matvec_dev(&device, &self.hi, &dev.hi, x, &ys, q8.as_ref())?
        };
        let logits = backend::head_gather_scale(
            lo,
            hi,
            dev.perm.clone(),
            dev.scale.clone(),
            backend::alloc_f32(&device, dev.n_vocab),
            dev.lo_rows,
            dev.n_vocab,
        );
        const CHUNKS: usize = 256;
        let tok = backend::argmax(
            logits,
            backend::alloc_f32(&device, CHUNKS),
            backend::alloc_f32(&device, CHUNKS),
            backend::alloc_f32(&device, 1),
            dev.n_vocab,
            CHUNKS,
        );
        let t = backend::read_u32(&tok, 1)?;
        t.first()
            .copied()
            .ok_or_else(|| "empty argmax output".into())
    }

    /// The same logits, with each half dotted on the device.
    ///
    /// A half is one packed matvec. The permutation only gathers the two
    /// result vectors into vocabulary order, which is a few hundred thousand
    /// indices and stays here. A packed activation is Q8, so the result is
    /// not bit-identical to [`Self::logits`]. EQ halves run through the EQ
    /// matvec; their companion scales multiply the result during the gather.
    pub fn logits_device(&self, x: &[f32], dev: &DeviceHead) -> Result<Vec<f32>, String> {
        if x.len() != self.n_embd {
            return Err(format!(
                "head reads {}-wide rows, the hidden state is {}",
                self.n_embd,
                x.len()
            ));
        }
        let device = backend::vulkan_device();
        let x_t = backend::upload_f32(&device, x);
        let q8 = if self.lo.kind != 0 || self.hi.kind != 0 {
            Some(quantize(&device, &x_t, self.n_embd)?)
        } else {
            None
        };
        let lo = half_matvec(&device, &self.lo, &dev.lo, &x_t, q8.as_ref())?;
        let hi = if self.hi.rows == 0 {
            Vec::new()
        } else {
            half_matvec(&device, &self.hi, &dev.hi, &x_t, q8.as_ref())?
        };
        let mut out = vec![0.0f32; self.n_vocab()];
        for (v, &src) in self.perm.iter().enumerate() {
            let src = src as usize;
            out[v] = if src < self.lo.rows {
                lo[src] * scaled_by(&self.lo, src)
            } else {
                let row = src - self.lo.rows;
                hi[row] * scaled_by(&self.hi, row)
            };
        }
        Ok(out)
    }
}

/// The companion multiplier for one stored row.
fn scaled_by(half: &HeadHalf, row: usize) -> f32 {
    half.tensor_scale * half.row_scale.get(row).copied().unwrap_or(1.0)
}

/// The two head halves resident on the device, with the vocabulary gather
/// (`perm`) and per-row companion scales uploaded once so a greedy argmax can
/// run without reading vocab-sized logits back.
pub struct DeviceHead {
    lo: backend::Tensor<1>,
    hi: backend::Tensor<1>,
    perm: backend::Tensor<1>,
    scale: backend::Tensor<1>,
    lo_rows: usize,
    n_vocab: usize,
}

fn quantize(
    device: &burn::tensor::Device,
    x: &backend::Tensor<1>,
    n: usize,
) -> Result<(backend::Tensor<1>, backend::Tensor<1>), String> {
    if n == 0 || !n.is_multiple_of(32) {
        return Err(format!("a Q8 activation must be a multiple of 32, got {n}"));
    }
    Ok(backend::quantize_q8(
        x.clone(),
        backend::alloc_f32(device, n),
        backend::alloc_f32(device, n / 32),
        n,
    ))
}

/// Like [`half_matvec`] but leaves the half's logits on the device (the
/// greedy path gathers and argmaxes there without a readback).
fn half_matvec_dev(
    device: &burn::tensor::Device,
    half: &HeadHalf,
    weights: &backend::Tensor<1>,
    x: &backend::Tensor<1>,
    ys: &backend::Tensor<1>,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
) -> Result<backend::Tensor<1>, String> {
    let out = backend::alloc_f32(device, half.rows);
    Ok(if half.kind == 0 {
        backend::matvec(
            0,
            weights.clone(),
            x.clone(),
            ys.clone(),
            out,
            half.rows,
            half.n_embd,
        )
    } else {
        let (y, ys) = q8.ok_or_else(|| format!("kind {} needs a Q8 activation", half.kind))?;
        backend::matvec(
            half.kind,
            weights.clone(),
            y.clone(),
            ys.clone(),
            out,
            half.rows,
            half.n_embd,
        )
    })
}

fn half_matvec(
    device: &burn::tensor::Device,
    half: &HeadHalf,
    weights: &backend::Tensor<1>,
    x: &backend::Tensor<1>,
    q8: Option<&(backend::Tensor<1>, backend::Tensor<1>)>,
) -> Result<Vec<f32>, String> {
    let out = backend::alloc_f32(device, half.rows);
    let dotted = if half.kind == 0 {
        let ys = backend::upload_f32(device, &[0.0]);
        backend::matvec(
            0,
            weights.clone(),
            x.clone(),
            ys,
            out,
            half.rows,
            half.n_embd,
        )
    } else {
        let (y, ys) = q8.ok_or_else(|| format!("kind {} needs a Q8 activation", half.kind))?;
        backend::matvec(
            half.kind,
            weights.clone(),
            y.clone(),
            ys.clone(),
            out,
            half.rows,
            half.n_embd,
        )
    };
    backend::read_f32(&dotted, half.rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half(rows: usize, n_embd: usize) -> HeadHalf {
        HeadHalf {
            bytes: vec![0u8; rows * n_embd * 4],
            kind: 0,
            rows,
            row_bytes: n_embd * 4,
            n_embd,
            tensor_scale: 1.0,
            row_scale: Vec::new(),
        }
    }

    /// A head whose stored rows are a known pattern, so the gather can be
    /// checked by which rows the logits came from.
    fn tiny(perm: &[i32], lo_rows: usize, hi_rows: usize) -> Head {
        let n_embd = 2;
        let mut lo = half(lo_rows, n_embd);
        for r in 0..lo_rows {
            let vals = [r as f32, 1.0f32];
            lo.bytes[r * 8..r * 8 + 8].copy_from_slice(
                &vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
        }
        let mut hi = half(hi_rows, n_embd);
        for r in 0..hi_rows {
            let vals = [(lo_rows + r) as f32, 1.0f32];
            hi.bytes[r * 8..r * 8 + 8].copy_from_slice(
                &vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
        }
        Head {
            lo,
            hi,
            perm: perm.to_vec(),
            n_embd,
        }
    }

    /// Two U27 rows and two U81 rows, gathered out of order. The device dot is
    /// Q8, so the bound is the codec kernel's, and the permutation still
    /// decides which logit is which.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_head_matches_the_host_gather() {
        let n_embd = 128usize;
        let lo = packed_half(hoshino_num::ggml::U27_1, 80, 2, n_embd);
        let hi = packed_half(hoshino_num::ggml::U81_1, 108, 2, n_embd);
        let head = Head {
            lo,
            hi,
            perm: vec![2, 0, 3, 1],
            n_embd,
        };
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.01 - 0.3).collect();
        let host = head.logits(&x).unwrap();
        let dev = head.to_device(&backend::vulkan_device()).unwrap();
        let device = head.logits_device(&x, &dev).unwrap();
        for (v, (g, want)) in device.iter().zip(&host).enumerate() {
            let (half, row) = head.source(v).unwrap();
            let at = row * half.row_bytes;
            let weights =
                dequant_row(half.kind, &half.bytes[at..at + half.row_bytes], n_embd).unwrap();
            let abs: f32 = weights.iter().zip(&x).map(|(w, a)| (w * a).abs()).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "entry {v}: device {g} vs host {want}"
            );
        }
    }

    /// An EQ head half runs through the packed EQ matvec on the device, and
    /// the companion scales still multiply the gathered logits.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_eq_head_applies_companion_scales() {
        let n_embd = 512usize;
        let row_bytes = n_embd / 256 * 35;
        let mut bytes = Vec::new();
        for r in 0..2 {
            for b in 0..n_embd / 256 {
                let mut blk: Vec<u8> = (0..35)
                    .map(|i| ((i * 17 + 3 + r * 7 + b * 5) & 0xff) as u8)
                    .collect();
                blk[0] = 0x38;
                bytes.extend_from_slice(&blk);
            }
        }
        let head = Head {
            lo: HeadHalf {
                bytes,
                kind: hoshino_num::ggml::EQ1,
                rows: 2,
                row_bytes,
                n_embd,
                tensor_scale: 0.5,
                row_scale: vec![0.5, 2.0],
            },
            hi: HeadHalf::empty(n_embd),
            perm: vec![1, 0],
            n_embd,
        };
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.01 - 1.3).collect();
        let host = head.logits(&x).unwrap();
        let dev = head.to_device(&backend::vulkan_device()).unwrap();
        let device = head.logits_device(&x, &dev).unwrap();
        for (v, (g, want)) in device.iter().zip(&host).enumerate() {
            let (half, row) = head.source(v).unwrap();
            let weights = half.row(row).unwrap();
            let abs: f32 = weights.iter().zip(&x).map(|(w, a)| (w * a).abs()).sum();
            assert!(
                (g - want).abs() <= 2e-3 * abs.max(1.0),
                "entry {v}: device {g} vs host {want}"
            );
        }
    }

    /// The device greedy path (gather + argmax on device) picks the same token
    /// as taking the argmax of the device logits vector on the host.
    #[test]
    #[ignore = "needs Vulkan GPU; run with --ignored after the GPU-idle gate"]
    fn device_greedy_matches_host_argmax_of_device_logits() {
        let n_embd = 128usize;
        let lo = packed_half(hoshino_num::ggml::U27_1, 80, 12, n_embd);
        let hi = packed_half(hoshino_num::ggml::U81_1, 108, 4, n_embd);
        let perm: Vec<i32> = (0..16).rev().collect();
        let head = Head {
            lo,
            hi,
            perm,
            n_embd,
        };
        let x: Vec<f32> = (0..n_embd)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let device = backend::vulkan_device();
        let dev = head.to_device(&device).unwrap();
        let host = head.logits_device(&x, &dev).unwrap();
        let want = host
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        let got = head
            .greedy_device(&backend::upload_f32(&device, &x), &dev)
            .unwrap();
        assert_eq!(got, want, "device greedy {got} vs host argmax {want}");
    }

    fn packed_half(kind: u32, block: usize, rows: usize, n_embd: usize) -> HeadHalf {
        let mut bytes = Vec::new();
        for r in 0..rows {
            let mut blk = vec![0u8; block];
            blk[0..2].copy_from_slice(&hoshino_num::f32_to_f16(1.0).to_le_bytes());
            blk[4] = 0x11 * (r as u8 + 1);
            bytes.extend_from_slice(&blk);
        }
        HeadHalf {
            bytes,
            kind,
            rows,
            row_bytes: block,
            n_embd,
            tensor_scale: 1.0,
            row_scale: Vec::new(),
        }
    }

    /// The permutation decides which word a logit belongs to: entry `v` comes
    /// from stored row `perm[v]`, whichever half that row is in.
    #[test]
    fn a_logit_comes_from_the_row_the_permutation_names() {
        // Three stored rows: two in the low half, one in the high.
        let head = tiny(&[2, 0, 1], 2, 1);
        assert_eq!(head.n_vocab(), 3);
        let x = [1.0f32, 0.0];
        // Entry 0 gathers row 2, which is high-half row 0, i.e. stored row 2.
        assert_eq!(head.logit(&x, 0).unwrap(), 2.0);
        assert_eq!(head.logit(&x, 1).unwrap(), 0.0);
        assert_eq!(head.logit(&x, 2).unwrap(), 1.0);
        // The half is chosen by where the row lives, not by the entry.
        assert_eq!(
            head.source(0).unwrap().0.rows,
            1,
            "entry 0 is in the high half"
        );
        assert_eq!(
            head.source(1).unwrap().0.rows,
            2,
            "entry 1 is in the low half"
        );
    }

    #[test]
    fn a_permutation_that_skips_or_repeats_a_row_is_refused() {
        let mut head = tiny(&[0, 0, 1], 2, 1);
        let err = head.check().unwrap_err();
        assert!(err.contains("gathered twice"), "{err}");
        head.perm = vec![0, 1, 3];
        let err = head.check().unwrap_err();
        assert!(err.contains("outside 0..3"), "{err}");
        head.perm = vec![0, 1];
        let err = head.check().unwrap_err();
        assert!(err.contains("for 3 stored rows"), "{err}");
        head.perm = vec![0, 1, 2];
        head.check().unwrap();
    }

    #[test]
    fn a_hidden_state_of_the_wrong_width_is_refused() {
        let head = tiny(&[0, 1, 2], 2, 1);
        let err = head.logit(&[1.0], 0).unwrap_err();
        assert!(err.contains("reads 2-wide rows"), "{err}");
        let err = head.logit(&[1.0, 0.0], 3).unwrap_err();
        assert!(err.contains("outside 0..3"), "{err}");
    }

    /// The real file: the permutation is a bijection, the two halves tile the
    /// vocabulary, and the logits land in vocabulary order.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn the_real_file_gathers_its_two_head_codecs() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let head = Head::load(&file, 2048).unwrap();
        assert_eq!(head.lo.rows, 207360);
        assert_eq!(head.hi.rows, 40960);
        assert_eq!(head.n_vocab(), 248320);
        assert_eq!(head.lo.kind, 66, "the low half is U27_1");
        assert_eq!(head.hi.kind, 68, "the high half is U81_1");

        let x: Vec<f32> = (0..2048)
            .map(|i| ((i * 13) % 97) as f32 / 97.0 - 0.5)
            .collect();
        // A handful of positions from each half, not all 248320.
        let mut seen_lo = 0usize;
        let mut seen_hi = 0usize;
        for v in (0..head.n_vocab()).step_by(4093) {
            let (half, _) = head.source(v).unwrap();
            if std::ptr::eq(half, &head.lo) {
                seen_lo += 1;
            } else {
                seen_hi += 1;
            }
            let l = head.logit(&x, v).unwrap();
            assert!(l.is_finite(), "vocabulary entry {v} produced {l}");
        }
        assert!(seen_lo > 0 && seen_hi > 0, "one half was never sampled");
    }
}
