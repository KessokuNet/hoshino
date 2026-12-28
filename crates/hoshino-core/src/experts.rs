//! Reading one routed expert out of a packed expert group.
//!
//! A routed-expert tensor stores every expert's rows one after another, so the
//! bytes of expert `e` are a contiguous window and reading it never touches the
//! experts the router did not pick. The group is mapped, not copied: a 256
//! expert layer is tens of megabytes and a token reads eight of them, and the
//! window stays mapped so the next token that picks the same expert faults
//! nothing. The router prefetches the experts it just named, so a cold one
//! starts faulting before the step reads the first of them.
//!
//! T-Qwen keeps the frequent experts in a second tensor of a different codec
//! (`ffn_*_exps_hi`, P5_1) and records which tensor an expert lives in with a
//! pair of index maps (`ffn_*_map_lo`, `ffn_*_map_hi`): entry `e` is the row
//! the expert occupies in that tensor, or `-1` when it lives in the other one.
//! An expert is in exactly one of the two.

use hoshino_gguf::loader::{GgufFile, Mapped, TensorInfo};
use hoshino_num::{block_bytes, elems_per_block};

/// Where one expert's rows sit inside its group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlice {
    /// GGML type id of the tensor the rows live in.
    pub kind: u32,
    /// Rows of the expert's own matrix.
    pub rows: usize,
    /// Columns of the expert's own matrix.
    pub cols: usize,
    /// First byte of the expert, relative to the group's first byte.
    pub offset: usize,
    /// Packed bytes of the expert.
    pub bytes: usize,
}

/// One routed-expert group: the mapped bytes plus the per-expert row index.
pub struct ExpertGroup {
    map: Mapped,
    /// Row each expert occupies, or `None` for an expert that is not in this
    /// group (it lives in the group's other half).
    row_of: Vec<Option<usize>>,
    kind: u32,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    /// Effective row scale per stored expert (`tensor_scale * row_scale`),
    /// laid out stored-expert major. Empty if the tensor has no companions.
    scales: Vec<f32>,
}

impl ExpertGroup {
    /// The group named `tensor`, indexed by `map_tensor`.
    ///
    /// `map_tensor` is one f32 per expert. A finite, non-negative entry is the
    /// row the expert occupies here; anything else means the expert is absent
    /// from this group.
    pub fn open(
        file: &GgufFile,
        tensor: &str,
        map_tensor: &str,
        n_expert: usize,
    ) -> Result<Self, String> {
        let info = file
            .tensor(tensor)
            .ok_or_else(|| format!("tensor {tensor} not found"))?;
        let (rows, cols, stored, row_bytes) = group_shape(tensor, info)?;
        let row_of = read_row_map(file, map_tensor, n_expert, stored)?;
        Self::from_parts(file, info, row_of, rows, cols, row_bytes)
    }

    /// The whole bank in one tensor, expert `e` at row `e`. A layer that does
    /// not split its experts ships no index map, because there is nothing to
    /// record.
    pub fn open_identity(file: &GgufFile, tensor: &str) -> Result<Self, String> {
        let info = file
            .tensor(tensor)
            .ok_or_else(|| format!("tensor {tensor} not found"))?;
        let (rows, cols, stored, row_bytes) = group_shape(tensor, info)?;
        let row_of = (0..stored).map(Some).collect();
        Self::from_parts(file, info, row_of, rows, cols, row_bytes)
    }

    fn from_parts(
        file: &GgufFile,
        info: &TensorInfo,
        row_of: Vec<Option<usize>>,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    ) -> Result<Self, String> {
        let (tensor_scale, row_scale) = crate::arch::scale::companions(file, &info.name)?;
        let stored = row_of.iter().filter(|r| r.is_some()).count();
        let scales = if tensor_scale.is_empty() && row_scale.is_empty() {
            Vec::new()
        } else {
            if tensor_scale.len() > 1 && tensor_scale.len() != stored {
                return Err(format!(
                    "{} has {} tensor scales for {stored} stored experts",
                    info.name,
                    tensor_scale.len()
                ));
            }
            if !row_scale.is_empty() && row_scale.len() < stored * rows {
                return Err(format!(
                    "{} has {} row scales, stored experts need {}",
                    info.name,
                    row_scale.len(),
                    stored * rows
                ));
            }
            let mut v = Vec::with_capacity(stored * rows);
            for s in 0..stored {
                let ts = match tensor_scale.as_slice() {
                    [] => 1.0,
                    [one] => *one,
                    all => all[s],
                };
                let base = s * rows;
                for r in 0..rows {
                    let rs = if row_scale.is_empty() {
                        1.0
                    } else {
                        row_scale[base + r]
                    };
                    v.push(ts * rs);
                }
            }
            v
        };
        Ok(Self {
            map: file.map_at(info.offset, info.size)?,
            row_of,
            kind: info.kind,
            rows,
            cols,
            row_bytes,
            scales,
        })
    }

    /// One expert as f32, with its companion scales applied. The trellis
    /// codecs have no device word, so the matvec that follows is an f32 one.
    pub fn decode(&self, expert: usize) -> Result<Vec<f32>, String> {
        let stored = self
            .row_of
            .get(expert)
            .and_then(|r| *r)
            .ok_or_else(|| format!("expert {expert} is not in this group"))?;
        let bytes = self
            .bytes(expert)
            .ok_or_else(|| format!("expert {expert} is not in this group"))?;
        let mut out = hoshino_num::dequant_row(self.kind, bytes, self.rows * self.cols)?;
        if self.scales.is_empty() {
            return Ok(out);
        }
        let base = stored * self.rows;
        if base + self.rows > self.scales.len() {
            return Err(format!(
                "expert {expert} needs {} row scales, the tensor has {}",
                base + self.rows,
                self.scales.len()
            ));
        }
        for r in 0..self.rows {
            let m = self.scales[base + r];
            if m != 1.0 {
                for v in &mut out[r * self.cols..(r + 1) * self.cols] {
                    *v *= m;
                }
            }
        }
        Ok(out)
    }

    /// Effective row scales per stored expert, stored-expert major, or empty
    /// when the tensor has no companions.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// First index of `expert`'s rows in [`scales`](Self::scales), or `None`
    /// when the group is unscaled or the expert lives in the other half.
    pub fn scale_offset(&self, expert: usize) -> Option<usize> {
        let stored = (*self.row_of.get(expert)?)?;
        (!self.scales.is_empty()).then_some(stored * self.rows)
    }

    pub fn kind(&self) -> u32 {
        self.kind
    }

    /// The whole mapped tensor when every expert is stored in expert order
    /// (`row_of[e] == Some(e)`, no split-codec map): expert `e`'s slice is at
    /// `e * rows * row_bytes`, so one write stages the whole bank.
    pub fn whole_slab(&self) -> Option<&[u8]> {
        let identity = self.row_of.iter().enumerate().all(|(e, r)| *r == Some(e));
        identity.then(|| self.map.as_slice())
    }

    /// The rows of expert `expert`, or `None` when the expert lives in the
    /// group's other half.
    pub fn slice(&self, expert: usize) -> Option<ExpertSlice> {
        let row = (*self.row_of.get(expert)?)?;
        Some(ExpertSlice {
            kind: self.kind,
            rows: self.rows,
            cols: self.cols,
            offset: row * self.rows * self.row_bytes,
            bytes: self.rows * self.row_bytes,
        })
    }

    /// Packed bytes of one expert. `None` when [`slice`](Self::slice) is.
    pub fn bytes(&self, expert: usize) -> Option<&[u8]> {
        let s = self.slice(expert)?;
        Some(&self.map[s.offset..s.offset + s.bytes])
    }

    /// Fault the named experts in ahead of the read that will use them.
    ///
    /// An id this half does not hold is skipped: it lives in the other half,
    /// and the caller passes the router's whole list to both. The hint is
    /// the kernel's to ignore, but a range outside the mapping is a bug in
    /// the slice math and comes back as an error.
    pub fn prefetch(&self, experts: &[usize]) -> Result<(), String> {
        use rayon::prelude::*;
        // Faults are disk waits; eight experts in series pay eight latencies.
        // Independent windows readahead in parallel, the faults overlap the
        // shared-expert launches already queued ahead of this call.
        experts
            .par_iter()
            .try_for_each(|&expert| -> Result<(), String> {
                let Some(slice) = self.slice(expert) else {
                    return Ok(());
                };
                self.map
                    .readahead(slice.offset, slice.bytes)
                    .map_err(|e| format!("prefetch of expert {expert} failed: {e}"))?;
                Ok(())
            })
    }

    /// Pin one expert's pages so a later fault stays resident.
    ///
    /// This is the hot set, one expert at a time. The whole group is not
    /// pinned: a layer's experts are larger than `RLIMIT_MEMLOCK`, and an
    /// expert this half does not hold is skipped rather than pinned in the
    /// other half by mistake.
    pub fn pin(&self, expert: usize) -> Result<(), String> {
        let Some(slice) = self.slice(expert) else {
            return Ok(());
        };
        self.map
            .lock_onfault(slice.offset, slice.bytes)
            .map_err(|e| format!("pin of expert {expert} failed: {e}"))
    }
}

/// Both halves of one projection: the bulk tensor and the frequent-expert one.
pub struct ExpertBank {
    pub lo: ExpertGroup,
    /// The frequent-expert codec. Absent on a layer that keeps every expert
    /// in `lo`; that layer also omits the index map, and expert `e` is row `e`.
    pub hi: Option<ExpertGroup>,
}

impl ExpertBank {
    /// `stem` is the projection without its tier, e.g. `blk.0.ffn_gate_exps`.
    /// The file names the halves `<stem>.weight` and `<stem>_hi.weight`. Gate
    /// and up share one index map (`ffn_gu_map`), the down projection has its
    /// own (`ffn_down_map`); each map is a `_lo` and a `_hi` tensor.
    pub fn open(file: &GgufFile, stem: &str) -> Result<Self, String> {
        let map = if stem.contains("down") {
            stem.replacen("ffn_down_exps", "ffn_down_map", 1)
        } else {
            stem.replacen("ffn_gate_exps", "ffn_gu_map", 1)
                .replacen("ffn_up_exps", "ffn_gu_map", 1)
        };
        let weight = format!("{stem}.weight");
        let map_lo = format!("{map}_lo.weight");
        // No map and no hi half: the tensor is the whole bank, in expert order.
        if file.tensor(&map_lo).is_none() {
            if file.tensor(&format!("{stem}_hi.weight")).is_some() {
                return Err(format!(
                    "{stem} has a hi half but no {map_lo} to say which expert lives where"
                ));
            }
            return Ok(Self {
                lo: ExpertGroup::open_identity(file, &weight)?,
                hi: None,
            });
        }
        let n_expert = file
            .tensor(&map_lo)
            .map(|t| (t.size / 4) as usize)
            .ok_or_else(|| format!("tensor {map_lo} not found"))?;
        Ok(Self {
            lo: ExpertGroup::open(file, &weight, &map_lo, n_expert)?,
            hi: if file.tensor(&format!("{stem}_hi.weight")).is_some() {
                Some(ExpertGroup::open(
                    file,
                    &format!("{stem}_hi.weight"),
                    &format!("{map}_hi.weight"),
                    n_expert,
                )?)
            } else {
                None
            },
        })
    }

    /// Which half holds `expert`, and its rows there.
    pub fn locate(&self, expert: usize) -> Result<(&ExpertGroup, ExpertSlice), String> {
        if let Some(s) = self.lo.slice(expert) {
            return Ok((&self.lo, s));
        }
        if let Some(hi) = &self.hi
            && let Some(s) = hi.slice(expert)
        {
            return Ok((hi, s));
        }
        Err(format!("expert {expert} is in neither half of the group"))
    }

    /// Packed bytes of expert `expert`, from whichever half holds it.
    pub fn bytes(&self, expert: usize) -> Result<&[u8], String> {
        let (group, slice) = self.locate(expert)?;
        Ok(&group.map[slice.offset..slice.offset + slice.bytes])
    }

    /// Pin one expert in whichever half holds it. The other experts stay mapped.
    pub fn pin(&self, expert: usize) -> Result<(), String> {
        let (group, _) = self.locate(expert)?;
        group.pin(expert)
    }

    /// The whole bank as one slab when both halves are unified in expert
    /// order (no split-codec map): one write stages all experts of a layer.
    pub fn whole_slab(&self) -> Option<&[u8]> {
        if self.hi.is_some() {
            return None;
        }
        self.lo.whole_slab()
    }

    /// Packed bytes of the largest expert slice in this bank, including the
    /// spare word the block loaders read past the tensor.
    pub fn max_slice_bytes(&self) -> usize {
        let mut max = 0;
        for group in [Some(&self.lo), self.hi.as_ref()].into_iter().flatten() {
            if let Some(slice) = group.slice(0) {
                max = max.max(slice.bytes);
            }
        }
        max + 4
    }

    /// Fault every named expert, whichever half holds it.
    ///
    /// Called with the router's top-k before any of those rows are read, so
    /// the faults overlap instead of landing inside the first matvec.
    pub fn prefetch(&self, experts: &[usize]) -> Result<(), String> {
        self.lo.prefetch(experts)?;
        match &self.hi {
            Some(hi) => hi.prefetch(experts),
            None => Ok(()),
        }
    }
}

/// `(rows, cols, stored, row_bytes)` of one expert-group tensor.
///
/// The third dimension is how many experts this half stores, not how many
/// the router has: the other half holds the rest.
fn group_shape(tensor: &str, info: &TensorInfo) -> Result<(usize, usize, usize, usize), String> {
    if info.shape.len() != 3 {
        return Err(format!(
            "{tensor} has shape {:?}, expected [cols, rows, experts]",
            info.shape
        ));
    }
    let cols = info.shape[0] as usize;
    let rows = info.shape[1] as usize;
    let stored = info.shape[2] as usize;
    let row_bytes = row_bytes_of(info.kind, cols)?;
    let slice = row_bytes
        .checked_mul(rows)
        .ok_or_else(|| format!("{tensor} expert slice overflows"))?;
    if slice
        .checked_mul(stored)
        .is_none_or(|n| n as u64 != info.size)
    {
        return Err(format!(
            "{tensor} is {} bytes, not {stored} experts of {rows} x {row_bytes}",
            info.size
        ));
    }
    Ok((rows, cols, stored, row_bytes))
}

fn row_bytes_of(kind: u32, cols: usize) -> Result<usize, String> {
    let unit = block_bytes(kind).ok_or_else(|| format!("unknown ggml kind {kind}"))?;
    match elems_per_block(kind) {
        Some(n) => {
            if !cols.is_multiple_of(n) {
                return Err(format!(
                    "kind {kind} packs {n} weights, but a row has {cols}"
                ));
            }
            Ok(cols / n * unit)
        }
        None => Ok(cols * unit),
    }
}

/// `n_expert` entries, each the row the expert occupies among the `stored`
/// rows this half keeps, or absent.
fn read_row_map(
    file: &GgufFile,
    name: &str,
    n_expert: usize,
    stored: usize,
) -> Result<Vec<Option<usize>>, String> {
    let info = file
        .tensor(name)
        .ok_or_else(|| format!("tensor {name} not found"))?;
    let bytes = file.read_tensor_bytes_at(info)?;
    if bytes.len() != n_expert * 4 {
        return Err(format!(
            "{name} is {} bytes, expected {n_expert} f32 entries",
            bytes.len()
        ));
    }
    let mut seen = vec![false; stored];
    let mut named = 0usize;
    let mut out = Vec::with_capacity(n_expert);
    for (e, chunk) in bytes.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes(chunk.try_into().unwrap());
        if v < 0.0 || !v.is_finite() {
            out.push(None);
            continue;
        }
        let row = v as usize;
        if row >= stored || seen[row] {
            return Err(format!(
                "{name} entry {e} names row {row}, but the group stores {stored} and each once"
            ));
        }
        seen[row] = true;
        named += 1;
        out.push(Some(row));
    }
    if named != stored {
        return Err(format!(
            "{name} names {named} experts, but the group stores {stored}"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_that_is_not_block_aligned_is_refused() {
        // T3_2 packs 512 weights. 100 is not a multiple of that.
        assert!(row_bytes_of(hoshino_num::ggml::T3_2, 100).is_err());
        assert_eq!(
            row_bytes_of(hoshino_num::ggml::T3_2, 2048).unwrap(),
            4 * 108
        );
    }

    /// Block 24 stores every gate expert in one tensor and ships no index map.
    #[test]
    #[ignore = "needs the T-Qwen4 GGUF"]
    fn a_layer_without_a_gate_map_keeps_experts_in_order() {
        let path = std::path::Path::new(
            "/mnt/scratch/hf/hub/TQwen4/T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: {path:?} is not here");
            return;
        }
        let file = hoshino_gguf::open_gguf(path).unwrap();
        let gate = ExpertBank::open(&file, "blk.24.ffn_gate_exps").unwrap();
        assert!(gate.hi.is_none());
        let row = gate.lo.slice(3).unwrap();
        assert_eq!(row.offset, 3 * row.bytes);
        assert!(gate.lo.slice(255).is_some());
        assert!(gate.lo.slice(256).is_none());
    }
}
