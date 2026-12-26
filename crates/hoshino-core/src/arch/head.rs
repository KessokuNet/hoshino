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
use hoshino_num::{dequant_row, row_bytes};

/// One half of the gathered head, still in its packed codec.
pub struct HeadHalf {
    pub bytes: Vec<u8>,
    pub kind: u32,
    pub rows: usize,
    pub row_bytes: usize,
    pub n_embd: usize,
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
        Ok(Self {
            bytes: file.read_tensor_bytes_at(info)?,
            kind: info.kind,
            rows: info.shape[1] as usize,
            row_bytes: rb,
            n_embd,
        })
    }

    /// Row `r` of this half, dequantized. Only the row is touched, so a head
    /// that is 250k rows wide costs one row per logit asked for.
    pub fn row(&self, r: usize) -> Result<Vec<f32>, String> {
        if r >= self.rows {
            return Err(format!("row {r} of a {}-row half", self.rows));
        }
        let at = r * self.row_bytes;
        dequant_row(self.kind, &self.bytes[at..at + self.row_bytes], self.n_embd)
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
