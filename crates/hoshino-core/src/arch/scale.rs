//! Companion scales stored next to a Magnitude weight.
//!
//! An EQ block's own scale is not the weight. The file also stores
//! `<stem>.scale` (one f32 for the matrix) and `<stem>.row_scale` (one f16 per
//! row). Both multiply the decoded row. A tensor without those companions,
//! which is every T-Qwen weight, is left alone.

use hoshino_gguf::loader::GgufFile;
use hoshino_num::dequant_row;

/// Multiply `data`, laid out as rows of `shape[0]`, by the weight's companions.
/// `row_off` is the first row of `data` inside the stored matrix, so a merged
/// tensor can scale the slice it actually decoded.
pub fn finish(file: &GgufFile, name: &str, data: &mut [f32], row_off: usize) -> Result<(), String> {
    let Some(info) = file.tensor(name) else {
        return Ok(());
    };
    let Some(&cols) = info.shape.first() else {
        return Ok(());
    };
    let cols = cols as usize;
    if cols == 0 || !data.len().is_multiple_of(cols) {
        return Err(format!(
            "{name} is {} wide, {} decoded values do not fill a row",
            cols,
            data.len()
        ));
    }
    let rows = data.len() / cols;
    let (tensor_scale, row_scale) = companions(file, name)?;
    let tensor_scale = match tensor_scale.as_slice() {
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
        if tensor_scale != 1.0 {
            for v in data.iter_mut() {
                *v *= tensor_scale;
            }
        }
        return Ok(());
    }
    if row_off + rows > row_scale.len() {
        return Err(format!(
            "{name} has {} row scales, rows {row_off}..{} do not fit",
            row_scale.len(),
            row_off + rows
        ));
    }
    for r in 0..rows {
        let m = tensor_scale * row_scale[row_off + r];
        for v in &mut data[r * cols..(r + 1) * cols] {
            *v *= m;
        }
    }
    Ok(())
}

/// `(tensor scales, row scales)` of `<stem>.weight`. Either side is empty when
/// the file does not store it. A stack (one scale per expert) keeps every
/// tensor scale; [`finish`] refuses that shape because it scales one matrix.
pub fn companions(file: &GgufFile, weight: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    let tensor_scale = read_f32(file, &format!("{stem}.scale"))?;
    let row_scale = read_f32(file, &format!("{stem}.row_scale"))?;
    Ok((tensor_scale, row_scale))
}

fn read_f32(file: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let Some(info) = file.tensor(name) else {
        return Ok(Vec::new());
    };
    let n: u64 = info.shape.iter().product();
    let bytes = file.read_tensor_bytes_at(info)?;
    dequant_row(info.kind, &bytes, n as usize)
}
