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

use hoshino_gguf::loader::{GgufFile, Mapped};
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
        if info.shape.len() != 3 {
            return Err(format!(
                "{tensor} has shape {:?}, expected [cols, rows, experts]",
                info.shape
            ));
        }
        let cols = info.shape[0] as usize;
        let rows = info.shape[1] as usize;
        // The third dimension is how many experts this half stores, not how
        // many the router has: the other half holds the rest.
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
        let row_of = read_row_map(file, map_tensor, n_expert, stored)?;
        Ok(Self {
            map: file.map_at(info.offset, info.size)?,
            row_of,
            kind: info.kind,
            rows,
            cols,
            row_bytes,
        })
    }

    pub fn kind(&self) -> u32 {
        self.kind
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
        for &expert in experts {
            let Some(slice) = self.slice(expert) else {
                continue;
            };
            self.map
                .willneed(slice.offset, slice.bytes)
                .map_err(|e| format!("prefetch of expert {expert} failed: {e}"))?;
        }
        Ok(())
    }
}

/// Both halves of one projection: the bulk tensor and the frequent-expert one.
pub struct ExpertBank {
    pub lo: ExpertGroup,
    /// The frequent-expert codec. T-Qwen4 ships it on 29 of the 40 trunk
    /// blocks and keeps all 256 experts in `lo` on the rest, so an absent half
    /// is ordinary: it holds no expert rather than an empty group.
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
        let n_expert = file
            .tensor(&format!("{map}_lo.weight"))
            .map(|t| (t.size / 4) as usize)
            .ok_or_else(|| format!("tensor {map}_lo.weight not found"))?;
        Ok(Self {
            lo: ExpertGroup::open(
                file,
                &format!("{stem}.weight"),
                &format!("{map}_lo.weight"),
                n_expert,
            )?,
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

fn row_bytes_of(kind: u32, cols: usize) -> Result<usize, String> {
    let unit = block_bytes(kind).ok_or_else(|| format!("unknown ggml kind {kind}"))?;
    match elems_per_block(kind) {
        Some(n) => {
            if cols % n != 0 {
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
}
