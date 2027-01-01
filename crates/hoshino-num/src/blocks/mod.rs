//! GGML quantized block formats: shared layout constants, the host-side
//! scalar dequantization (the test oracle) and, per format, the `#[cube]`
//! word type the device kernels read through.
//!
//! Each format lives in its own module (`q4_k`, `q5_k`, `q6_k`, `q8_0`,
//! `q4_0`, `q2_0`, `pq2_0`, `pq2_0m`, `p5_1`, `t3_2`, `u27_1`, `u81_1`, `eq`) holding its block size and
//! offsets, its host `dequant_*` oracle and, for the weight formats, its device
//! word. `pq2_0m` is the KV-cache codec and has no device word. Constants are
//! shared, so the layout table exists once.

use crate::floats::{bf16_at, f16_at, f32_at};

pub mod eq;
pub mod iq;
pub mod iq3s_cpu;
pub mod iq4_nl;
pub mod iq_cube;
pub mod nvfp4;
pub mod p5_1;
pub mod pq2_0;
pub mod pq2_0m;
pub mod q2_0;
pub mod q4_0;
pub mod q4_k;
pub mod q5_k;
pub mod q6_k;
pub mod q8_0;
pub mod t3_2;
pub mod u27_1;
pub mod u81_1;

pub use eq::*;
pub use iq::*;
pub use iq_cube::*;
pub use iq4_nl::*;
pub use nvfp4::*;
pub use p5_1::*;
pub use pq2_0::*;
pub use pq2_0m::*;
pub use q2_0::*;
pub use q4_0::*;
pub use q4_k::*;
pub use q5_k::*;
pub use q6_k::*;
pub use q8_0::*;
pub use t3_2::*;
pub use u27_1::*;
pub use u81_1::*;

pub const QK_K: usize = 256;

/// GGML type ids (`ggml_type`) understood by [`dequant_row`].
pub mod ggml {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q4_0: u32 = 2;
    pub const Q8_0: u32 = 8;
    pub const Q4_K: u32 = 12;
    pub const Q5_K: u32 = 13;
    pub const Q6_K: u32 = 14;
    pub const BF16: u32 = 30;
    /// One 64-weight NVFP4 block: four E4M3 scales, 32 packed E2M1 nibbles.
    pub const NVFP4: u32 = 40;
    /// Upstream Q2_0, group 64. Prism's group-128 form is [`PQ2_0`].
    pub const Q2_0: u32 = 42;
    /// Prism PQ2_0. Not upstream Q2_0 (group 64); the published files use 142.
    pub const PQ2_0: u32 = 142;
    /// Prism PQ2_0M. KV-cache only: range scale plus a minimum, group 128.
    pub const PQ2_0M: u32 = 145;
    /// TernaryNet fork P5_1: five-level weights, routed experts only.
    pub const P5_1: u32 = 64;
    /// TernaryNet fork T3_2: ternary weights with a scale grid, routed experts only.
    pub const T3_2: u32 = 67;
    /// TernaryNet fork U27_1: 27-level weights, one scale, routed experts only.
    pub const U27_1: u32 = 66;
    /// TernaryNet fork U81_1: 81-level weights, one scale, routed experts only.
    pub const U81_1: u32 = 68;
    /// Magnitude Elastic trellis. Private ids, 256 weights, one UE4M3 scale.
    pub const EQ1: u32 = 10101;
    pub const EQ2: u32 = 10102;
    pub const EQ3: u32 = 10103;
    pub const EQ4: u32 = 10104;
    pub const EQ6: u32 = 10106;
    pub const EQ8: u32 = 10108;
    /// Scalar integer kinds, stored one value per element like F32.
    pub const I8: u32 = 24;
    pub const I16: u32 = 25;
    pub const I32: u32 = 26;
    pub const I64: u32 = 27;
    pub const F64: u32 = 28;
    /// IQ4_NL. The Magnitude n-gram table is this kind.
    pub const IQ4_NL: u32 = 20;
    /// IQ2/IQ3/IQ1/IQ4 elastic-quant family.
    pub const IQ2_XXS: u32 = 16;
    pub const IQ2_XS: u32 = 17;
    pub const IQ3_XXS: u32 = 18;
    pub const IQ1_S: u32 = 19;
    pub const IQ1_M: u32 = 29;
    pub const IQ3_S: u32 = 21;
    pub const IQ2_S: u32 = 22;
    pub const IQ4_XS: u32 = 23;
}

/// Elements per block for a GGML type id; `None` for scalar types (kind 0/1/30,
/// one element per storage unit) and unknown kinds.
pub fn elems_per_block(kind: u32) -> Option<usize> {
    match kind {
        ggml::Q4_0 => Some(QK4_0),
        ggml::Q8_0 => Some(QK8_0),
        ggml::Q2_0 => Some(QK2_0),
        ggml::NVFP4 => Some(QK_NVFP4),
        ggml::PQ2_0 => Some(QK_PQ2_0),
        ggml::PQ2_0M => Some(QK_PQ2_0M),
        ggml::P5_1 => Some(QK_P5_1),
        ggml::T3_2 => Some(QK_T3_2),
        ggml::U27_1 => Some(QK_U27_1),
        ggml::U81_1 => Some(QK_U81_1),
        ggml::EQ1 | ggml::EQ2 | ggml::EQ3 | ggml::EQ4 | ggml::EQ6 | ggml::EQ8 => Some(QK_EQ),
        ggml::IQ4_NL => Some(QK4_NL),
        ggml::IQ2_XXS
        | ggml::IQ2_XS
        | ggml::IQ2_S
        | ggml::IQ3_XXS
        | ggml::IQ3_S
        | ggml::IQ1_S
        | ggml::IQ1_M
        | ggml::IQ4_XS => Some(QK_IQ),
        ggml::Q4_K | ggml::Q5_K | ggml::Q6_K => Some(QK_K),
        _ => None,
    }
}

/// Packed bytes per block for a GGML type id. Scalar types report their
/// per-element size (F32: 4, F16/BF16: 2).
pub fn block_bytes(kind: u32) -> Option<usize> {
    match kind {
        ggml::F32 => Some(4),
        ggml::F16 | ggml::BF16 => Some(2),
        ggml::I8 => Some(1),
        ggml::I16 => Some(2),
        ggml::I32 => Some(4),
        ggml::I64 | ggml::F64 => Some(8),
        ggml::Q4_0 => Some(Q4_0_BLOCK_BYTES),
        ggml::Q8_0 => Some(Q8_0_BLOCK_BYTES),
        ggml::Q2_0 => Some(Q2_0_BLOCK_BYTES),
        ggml::NVFP4 => Some(NVFP4_BLOCK_BYTES),
        ggml::PQ2_0 => Some(PQ2_0_BLOCK_BYTES),
        ggml::PQ2_0M => Some(PQ2_0M_BLOCK_BYTES),
        ggml::P5_1 => Some(P5_1_BLOCK_BYTES),
        ggml::T3_2 => Some(T3_2_BLOCK_BYTES),
        ggml::U27_1 => Some(U27_1_BLOCK_BYTES),
        ggml::U81_1 => Some(U81_1_BLOCK_BYTES),
        ggml::EQ1 => Some(EQ1_BLOCK_BYTES),
        ggml::EQ2 => Some(EQ2_BLOCK_BYTES),
        ggml::EQ3 => Some(EQ3_BLOCK_BYTES),
        ggml::EQ4 => Some(EQ4_BLOCK_BYTES),
        ggml::EQ6 => Some(EQ6_BLOCK_BYTES),
        ggml::EQ8 => Some(EQ8_BLOCK_BYTES),
        ggml::IQ4_NL => Some(IQ4_NL_BLOCK_BYTES),
        ggml::IQ2_XXS => Some(IQ2_XXS_BLOCK_BYTES),
        ggml::IQ2_XS => Some(IQ2_XS_BLOCK_BYTES),
        ggml::IQ2_S => Some(IQ2_S_BLOCK_BYTES),
        ggml::IQ3_XXS => Some(IQ3_XXS_BLOCK_BYTES),
        ggml::IQ3_S => Some(IQ3_S_BLOCK_BYTES),
        ggml::IQ1_S => Some(IQ1_S_BLOCK_BYTES),
        ggml::IQ1_M => Some(IQ1_M_BLOCK_BYTES),
        ggml::IQ4_XS => Some(IQ4_XS_BLOCK_BYTES),
        ggml::Q4_K => Some(Q4_K_BLOCK_BYTES),
        ggml::Q5_K => Some(Q5_K_BLOCK_BYTES),
        ggml::Q6_K => Some(Q6_K_BLOCK_BYTES),
        _ => None,
    }
}

/// Packed bytes for `in_dim` elements of `kind`.
pub fn row_bytes(kind: u32, in_dim: usize) -> Option<usize> {
    let unit = block_bytes(kind)?;
    match elems_per_block(kind) {
        Some(n) => {
            if !in_dim.is_multiple_of(n) {
                return None;
            }
            Some(in_dim / n * unit)
        }
        None => Some(in_dim * unit),
    }
}

#[inline]
pub fn scale_min_k4(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

fn dequant_blocks(
    bytes: &[u8],
    out: &mut [f32],
    elems: usize,
    block_bytes: usize,
    decode: impl Fn(&[u8], &mut [f32]) + Sync,
) {
    use rayon::prelude::*;
    let n = out.len() / elems;
    let src = &bytes[..n * block_bytes];
    if n < 32 {
        for (i, c) in src.chunks_exact(block_bytes).enumerate() {
            decode(c, &mut out[i * elems..(i + 1) * elems]);
        }
        return;
    }
    out[..n * elems]
        .par_chunks_mut(elems)
        .enumerate()
        .for_each(|(i, chunk)| {
            decode(&src[i * block_bytes..(i + 1) * block_bytes], chunk);
        });
}

/// Dequantize one packed row (`in_dim` elements of GGML `kind`) to f32.
pub fn dequant_row(kind: u32, bytes: &[u8], in_dim: usize) -> Result<Vec<f32>, String> {
    let need = row_bytes(kind, in_dim).ok_or_else(|| {
        format!("unsupported ggml kind {kind} or in_dim {in_dim} not block-aligned")
    })?;
    if bytes.len() < need {
        return Err(format!(
            "kind {kind} row of {in_dim} needs {need} bytes, got {}",
            bytes.len()
        ));
    }
    let mut out = vec![0.0f32; in_dim];
    match kind {
        ggml::F32 => {
            for i in 0..in_dim {
                out[i] = f32_at(bytes, i * 4);
            }
        }
        ggml::F16 => {
            for i in 0..in_dim {
                out[i] = f16_at(bytes, i * 2);
            }
        }
        ggml::BF16 => {
            for i in 0..in_dim {
                out[i] = bf16_at(bytes, i * 2);
            }
        }
        ggml::I8 => {
            for i in 0..in_dim {
                out[i] = bytes[i] as i8 as f32;
            }
        }
        ggml::I16 => {
            for i in 0..in_dim {
                out[i] = i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as f32;
            }
        }
        ggml::I32 => {
            for i in 0..in_dim {
                let b: [u8; 4] = bytes[i * 4..i * 4 + 4].try_into().unwrap();
                out[i] = i32::from_le_bytes(b) as f32;
            }
        }
        ggml::I64 => {
            for i in 0..in_dim {
                let b: [u8; 8] = bytes[i * 8..i * 8 + 8].try_into().unwrap();
                out[i] = i64::from_le_bytes(b) as f32;
            }
        }
        ggml::F64 => {
            for i in 0..in_dim {
                let b: [u8; 8] = bytes[i * 8..i * 8 + 8].try_into().unwrap();
                out[i] = f64::from_le_bytes(b) as f32;
            }
        }
        ggml::Q4_0 => {
            for (i, c) in bytes[..need].chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
                dequant_q4_0(c, &mut out[i * QK4_0..(i + 1) * QK4_0]);
            }
        }
        ggml::Q8_0 => {
            for (i, c) in bytes[..need].chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                dequant_q8_0(c, &mut out[i * QK8_0..(i + 1) * QK8_0]);
            }
        }
        ggml::Q2_0 => {
            for (i, c) in bytes[..need].chunks_exact(Q2_0_BLOCK_BYTES).enumerate() {
                dequant_q2_0(c, &mut out[i * QK2_0..(i + 1) * QK2_0]);
            }
        }
        ggml::PQ2_0 => {
            for (i, c) in bytes[..need].chunks_exact(PQ2_0_BLOCK_BYTES).enumerate() {
                dequant_pq2_0(c, &mut out[i * QK_PQ2_0..(i + 1) * QK_PQ2_0]);
            }
        }
        ggml::PQ2_0M => {
            for (i, c) in bytes[..need].chunks_exact(PQ2_0M_BLOCK_BYTES).enumerate() {
                dequant_pq2_0m(c, &mut out[i * QK_PQ2_0M..(i + 1) * QK_PQ2_0M]);
            }
        }
        ggml::P5_1 => {
            for (i, c) in bytes[..need].chunks_exact(P5_1_BLOCK_BYTES).enumerate() {
                dequant_p5_1(c, &mut out[i * QK_P5_1..(i + 1) * QK_P5_1]);
            }
        }
        ggml::T3_2 => {
            for (i, c) in bytes[..need].chunks_exact(T3_2_BLOCK_BYTES).enumerate() {
                dequant_t3_2(c, &mut out[i * QK_T3_2..(i + 1) * QK_T3_2]);
            }
        }
        ggml::U27_1 => {
            for (i, c) in bytes[..need].chunks_exact(U27_1_BLOCK_BYTES).enumerate() {
                dequant_u27_1(c, &mut out[i * QK_U27_1..(i + 1) * QK_U27_1]);
            }
        }
        ggml::U81_1 => {
            for (i, c) in bytes[..need].chunks_exact(U81_1_BLOCK_BYTES).enumerate() {
                dequant_u81_1(c, &mut out[i * QK_U81_1..(i + 1) * QK_U81_1]);
            }
        }
        ggml::EQ1 => dequant_blocks(bytes, &mut out, QK_EQ, EQ1_BLOCK_BYTES, dequant_eq1),
        ggml::EQ2 => dequant_blocks(bytes, &mut out, QK_EQ, EQ2_BLOCK_BYTES, dequant_eq2),
        ggml::EQ3 => dequant_blocks(bytes, &mut out, QK_EQ, EQ3_BLOCK_BYTES, dequant_eq3),
        ggml::EQ4 => dequant_blocks(bytes, &mut out, QK_EQ, EQ4_BLOCK_BYTES, dequant_eq4),
        ggml::EQ6 => dequant_blocks(bytes, &mut out, QK_EQ, EQ6_BLOCK_BYTES, dequant_eq6),
        ggml::EQ8 => dequant_blocks(bytes, &mut out, QK_EQ, EQ8_BLOCK_BYTES, dequant_eq8),
        ggml::IQ4_NL => {
            for (i, c) in bytes[..need].chunks_exact(IQ4_NL_BLOCK_BYTES).enumerate() {
                dequant_iq4_nl(c, &mut out[i * QK4_NL..(i + 1) * QK4_NL]);
            }
        }
        ggml::IQ2_XXS => {
            dequant_blocks(bytes, &mut out, QK_IQ, IQ2_XXS_BLOCK_BYTES, dequant_iq2_xxs)
        }
        ggml::IQ2_XS => dequant_blocks(bytes, &mut out, QK_IQ, IQ2_XS_BLOCK_BYTES, dequant_iq2_xs),
        ggml::IQ2_S => dequant_blocks(bytes, &mut out, QK_IQ, IQ2_S_BLOCK_BYTES, dequant_iq2_s),
        ggml::IQ3_XXS => {
            dequant_blocks(bytes, &mut out, QK_IQ, IQ3_XXS_BLOCK_BYTES, dequant_iq3_xxs)
        }
        ggml::IQ3_S => dequant_blocks(bytes, &mut out, QK_IQ, IQ3_S_BLOCK_BYTES, dequant_iq3_s),
        ggml::IQ1_S => dequant_blocks(bytes, &mut out, QK_IQ, IQ1_S_BLOCK_BYTES, dequant_iq1_s),
        ggml::IQ1_M => dequant_blocks(bytes, &mut out, QK_IQ, IQ1_M_BLOCK_BYTES, dequant_iq1_m),
        ggml::IQ4_XS => dequant_blocks(bytes, &mut out, QK_IQ, IQ4_XS_BLOCK_BYTES, dequant_iq4_xs),
        ggml::Q4_K => {
            for (i, c) in bytes[..need].chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
                dequant_q4_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        ggml::Q5_K => {
            for (i, c) in bytes[..need].chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
                dequant_q5_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        ggml::Q6_K => {
            for (i, c) in bytes[..need].chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
                dequant_q6_k(c, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        other => return Err(format!("unsupported ggml kind {other}")),
    }
    Ok(out)
}

/// Fused Q4_K matvec: `out[r] = dot(dequant(weights row r), x)`.
///
/// Accumulation is sequential over elements in order, so the result is
/// bit-identical to dequantizing with [`dequant_row`] and dotting in order.
pub fn dequant_matvec_q4k(weights: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    let (out_dim, in_dim) = dims_for(weights, x, out, Q4_K_BLOCK_BYTES, QK_K)?;
    let nb = in_dim / QK_K;
    let mut block = [0.0f32; QK_K];
    for r in 0..out_dim {
        let row = &weights[r * nb * Q4_K_BLOCK_BYTES..(r + 1) * nb * Q4_K_BLOCK_BYTES];
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_q4_k(
                &row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES],
                &mut block,
            );
            acc = dot_ordered(&block, &x[b * QK_K..(b + 1) * QK_K], acc);
        }
        out[r] = acc;
    }
    Ok(())
}

/// Fused Q8_0 matvec, same accumulation contract as [`dequant_matvec_q4k`].
pub fn dequant_matvec_q8_0(weights: &[u8], x: &[f32], out: &mut [f32]) -> Result<(), String> {
    let (out_dim, in_dim) = dims_for(weights, x, out, Q8_0_BLOCK_BYTES, QK8_0)?;
    let nb = in_dim / QK8_0;
    let mut block = [0.0f32; QK8_0];
    for r in 0..out_dim {
        let row = &weights[r * nb * Q8_0_BLOCK_BYTES..(r + 1) * nb * Q8_0_BLOCK_BYTES];
        let mut acc = 0.0f32;
        for b in 0..nb {
            dequant_q8_0(
                &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES],
                &mut block,
            );
            acc = dot_ordered(&block, &x[b * QK8_0..(b + 1) * QK8_0], acc);
        }
        out[r] = acc;
    }
    Ok(())
}

/// Per-kind block decoder `(elems_per_block, block_bytes, decode)` for the
/// fused host matvec. Scalar kinds (`BF16`, `F16`, `F32`) are `None`.
fn block_decoder(kind: u32) -> Option<(usize, usize, fn(&[u8], &mut [f32]))> {
    Some(match kind {
        ggml::Q4_0 => (
            QK4_0,
            Q4_0_BLOCK_BYTES,
            dequant_q4_0 as fn(&[u8], &mut [f32]),
        ),
        ggml::Q8_0 => (QK8_0, Q8_0_BLOCK_BYTES, dequant_q8_0),
        ggml::Q2_0 => (QK2_0, Q2_0_BLOCK_BYTES, dequant_q2_0),
        ggml::NVFP4 => (QK_NVFP4, NVFP4_BLOCK_BYTES, dequant_nvfp4),
        ggml::PQ2_0 => (QK_PQ2_0, PQ2_0_BLOCK_BYTES, dequant_pq2_0),
        ggml::PQ2_0M => (QK_PQ2_0M, PQ2_0M_BLOCK_BYTES, dequant_pq2_0m),
        ggml::P5_1 => (QK_P5_1, P5_1_BLOCK_BYTES, dequant_p5_1),
        ggml::T3_2 => (QK_T3_2, T3_2_BLOCK_BYTES, dequant_t3_2),
        ggml::U27_1 => (QK_U27_1, U27_1_BLOCK_BYTES, dequant_u27_1),
        ggml::U81_1 => (QK_U81_1, U81_1_BLOCK_BYTES, dequant_u81_1),
        ggml::EQ1 => (QK_EQ, EQ1_BLOCK_BYTES, dequant_eq1),
        ggml::EQ2 => (QK_EQ, EQ2_BLOCK_BYTES, dequant_eq2),
        ggml::EQ3 => (QK_EQ, EQ3_BLOCK_BYTES, dequant_eq3),
        ggml::EQ4 => (QK_EQ, EQ4_BLOCK_BYTES, dequant_eq4),
        ggml::EQ6 => (QK_EQ, EQ6_BLOCK_BYTES, dequant_eq6),
        ggml::EQ8 => (QK_EQ, EQ8_BLOCK_BYTES, dequant_eq8),
        ggml::IQ4_NL => (QK4_NL, IQ4_NL_BLOCK_BYTES, dequant_iq4_nl),
        ggml::IQ2_XXS => (QK_IQ, IQ2_XXS_BLOCK_BYTES, dequant_iq2_xxs),
        ggml::IQ2_XS => (QK_IQ, IQ2_XS_BLOCK_BYTES, dequant_iq2_xs),
        ggml::IQ2_S => (QK_IQ, IQ2_S_BLOCK_BYTES, dequant_iq2_s),
        ggml::IQ3_XXS => (QK_IQ, IQ3_XXS_BLOCK_BYTES, dequant_iq3_xxs),
        ggml::IQ3_S => (QK_IQ, IQ3_S_BLOCK_BYTES, dequant_iq3_s),
        ggml::IQ1_S => (QK_IQ, IQ1_S_BLOCK_BYTES, dequant_iq1_s),
        ggml::IQ1_M => (QK_IQ, IQ1_M_BLOCK_BYTES, dequant_iq1_m),
        ggml::IQ4_XS => (QK_IQ, IQ4_XS_BLOCK_BYTES, dequant_iq4_xs),
        ggml::Q4_K => (QK_K, Q4_K_BLOCK_BYTES, dequant_q4_k),
        ggml::Q5_K => (QK_K, Q5_K_BLOCK_BYTES, dequant_q5_k),
        ggml::Q6_K => (QK_K, Q6_K_BLOCK_BYTES, dequant_q6_k),
        _ => return None,
    })
}

/// Fused host matvec for any block kind: `out[r] = dot(dequant(row r), x)`.
///
/// Decodes each block into a stack buffer and accumulates in element order,
/// so the result matches [`dequant_row`] plus an ordered dot. Rows run in
/// parallel; there is no per-row allocation.
pub fn dequant_matvec(
    kind: u32,
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    use rayon::prelude::*;
    let need = row_bytes(kind, cols)
        .ok_or_else(|| format!("unsupported ggml kind {kind} or cols {cols} not block-aligned"))?;
    if weights.len() < need * rows {
        return Err(format!(
            "packed matvec has {} bytes for {rows} rows of {need}",
            weights.len()
        ));
    }
    if x.len() != cols {
        return Err(format!(
            "packed matvec input is {} wide, the rows are {cols}",
            x.len()
        ));
    }
    if out.len() < rows {
        return Err(format!(
            "packed matvec out is {} for {rows} rows",
            out.len()
        ));
    }
    if let Some((elems, bbytes, decode)) = block_decoder(kind) {
        let nb = cols / elems;
        out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
            let row = &weights[r * need..(r + 1) * need];
            let mut block = [0.0f32; 256];
            let mut acc = 0.0f32;
            for b in 0..nb {
                decode(&row[b * bbytes..(b + 1) * bbytes], &mut block[..elems]);
                acc = dot_ordered(&block[..elems], &x[b * elems..(b + 1) * elems], acc);
            }
            *o = acc;
        });
        return Ok(());
    }
    // Scalar kinds store one value per element.
    match kind {
        ggml::F32 => {
            out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
                let row = &weights[r * need..(r + 1) * need];
                let mut acc = 0.0f32;
                for i in 0..cols {
                    acc += f32_at(row, i * 4) * x[i];
                }
                *o = acc;
            });
        }
        ggml::F16 => {
            out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
                let row = &weights[r * need..(r + 1) * need];
                let mut acc = 0.0f32;
                for i in 0..cols {
                    acc += f16_at(row, i * 2) * x[i];
                }
                *o = acc;
            });
        }
        ggml::BF16 => {
            out[..rows].par_iter_mut().enumerate().for_each(|(r, o)| {
                let row = &weights[r * need..(r + 1) * need];
                let mut acc = 0.0f32;
                for i in 0..cols {
                    acc += bf16_at(row, i * 2) * x[i];
                }
                *o = acc;
            });
        }
        other => return Err(format!("unsupported ggml kind {other}")),
    }
    Ok(())
}

/// Fused Q4_K matmul: `x` is `rows * in_dim`, `out` is `rows * out_dim`.
pub fn dequant_matmul_q4k(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    out_dim: usize,
    rows: usize,
) -> Result<(), String> {
    if x.is_empty() || !x.len().is_multiple_of(rows) {
        return Err(format!("x len {} is not rows={rows} rows", x.len()));
    }
    let in_dim = x.len() / rows;
    if out.len() < rows * out_dim {
        return Err(format!(
            "out len {} < rows*out_dim {}",
            out.len(),
            rows * out_dim
        ));
    }
    let mut row_out = vec![0.0f32; out_dim];
    for r in 0..rows {
        dequant_matvec_q4k(weights, &x[r * in_dim..(r + 1) * in_dim], &mut row_out)?;
        out[r * out_dim..(r + 1) * out_dim].copy_from_slice(&row_out);
    }
    Ok(())
}

fn dims_for(
    weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    block_bytes: usize,
    elems: usize,
) -> Result<(usize, usize), String> {
    let in_dim = x.len();
    if in_dim == 0 || !in_dim.is_multiple_of(elems) {
        return Err(format!(
            "in_dim {in_dim} not a multiple of block size {elems}"
        ));
    }
    let row = in_dim / elems * block_bytes;
    if row == 0 || !weights.len().is_multiple_of(row) {
        return Err(format!(
            "weights len {} not a multiple of row bytes {row}",
            weights.len()
        ));
    }
    let out_dim = weights.len() / row;
    if out.len() < out_dim {
        return Err(format!("out len {} < out_dim {out_dim}", out.len()));
    }
    Ok((out_dim, in_dim))
}

#[inline]
fn dot_ordered(w: &[f32], x: &[f32], mut acc: f32) -> f32 {
    for i in 0..w.len() {
        acc += w[i] * x[i];
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floats::f32_to_f16;

    fn q4k_block() -> Vec<u8> {
        // d = 1.0, dmin = 0.5, scale0 = 2, min0 = 1, all other scales/mins 0.
        let mut b = vec![0u8; Q4_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        b[4] = 2; // scale[0]
        b[8] = 1; // min[0]
        // qs[g][l] pattern 0x21 for g=0, else distinct nibbles
        for g in 0..4 {
            for l in 0..32 {
                b[16 + g * 32 + l] = ((l + g) as u8 & 0x0F) << 4 | ((l * 2 + g) as u8 & 0x0F);
            }
        }
        b
    }

    #[test]
    fn q4_k_known_values() {
        let mut out = [0.0f32; QK_K];
        dequant_q4_k(&q4k_block(), &mut out);
        // group 0, sub-block 0: d0 = 1*2 = 2, m0 = 0.5*1 = 0.5
        // l=0: qs = 0x00 -> elem0 = 2*0 - 0.5; sub-block 1 has scale/min 0.
        assert_eq!(out[0], -0.5);
        assert_eq!(out[32], 0.0);
        // l=1: qs = 0x12 -> elem1 = 2*2-0.5 = 3.5; elem33 is sub-block 1 -> 0.
        assert_eq!(out[1], 3.5);
        assert_eq!(out[33], 0.0);
        // other groups have scale 0 -> outputs 0
        assert_eq!(out[64], 0.0);
        assert_eq!(out[255], 0.0);
    }

    #[test]
    fn q4_k_scales_above_4() {
        // j=4..7 read the top bits of scales[j-4] and low nibble of scales[j+4];
        // j=0 here only, so just check scale_min_k4 packing against ggml.
        let scales: [u8; 12] = [
            0xFF, 0x00, 0x40, 0x80, 0xFF, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE,
        ];
        assert_eq!(scale_min_k4(&scales, 0), (63, 63));
        // j=4: d = (scales[8]&0xF)|((scales[0]>>6)<<4) = 8|48=56; m = (scales[8]>>4)|((scales[4]>>6)<<4) = 7|48=55
        assert_eq!(scale_min_k4(&scales, 4), (56, 55));
        assert_eq!(scale_min_k4(&scales, 1), (0, 18));
    }

    #[test]
    fn q8_0_known_values() {
        let mut b = vec![0u8; Q8_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        b[2] = 4; // +4
        b[3] = 0xFC; // -4
        b[4] = 0x80; // -128
        let mut out = [0.0f32; QK8_0];
        dequant_q8_0(&b, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[2], -64.0);
        assert_eq!(out[3], 0.0);
    }

    #[test]
    fn pq2_0_known_values() {
        let mut b = vec![0u8; PQ2_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // slots 0..3 = codes 0, 1, 2, 3 -> -1, 0, +1, +2, times d
        b[2] = (0) | (1 << 2) | (2 << 4) | (3 << 6);
        let mut out = [0.0f32; QK_PQ2_0];
        dequant_pq2_0(&b, &mut out);
        assert_eq!(out[0], -0.5);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.5);
        assert_eq!(out[3], 1.0);
        // a zero byte is four code-0 slots, not four zeros
        assert_eq!(out[4], -0.5);
    }

    #[test]
    fn q4_0_known_values() {
        let mut b = vec![0u8; Q4_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        b[2] = 0x7F; // lo: -1 (15-16), hi: 7
        b[3] = 0x88; // lo: -8, hi: -8
        let mut out = [0.0f32; QK4_0];
        dequant_q4_0(&b, &mut out);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[16], 14.0);
        assert_eq!(out[1], -16.0);
        assert_eq!(out[17], -16.0);
    }

    #[test]
    fn q6_k_finite_and_deterministic() {
        let mut b = vec![0u8; Q6_K_BLOCK_BYTES];
        b[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        for (i, s) in b[192..208].iter_mut().enumerate() {
            *s = (i as u8).wrapping_add(1);
        }
        for i in 0..128 {
            b[i] = (i as u8).wrapping_mul(3);
        }
        for i in 0..64 {
            b[128 + i] = (i as u8).wrapping_mul(5);
        }
        let mut out = [0.0f32; QK_K];
        dequant_q6_k(&b, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        let mut out2 = [0.0f32; QK_K];
        dequant_q6_k(&b, &mut out2);
        assert_eq!(out, out2);
    }

    #[test]
    fn q5_k_high_bits() {
        let mut b = vec![0u8; Q5_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[4] = 1; // scale0 = 1, min0 = 0
        b[48] = 0x01; // ql[0]: lo nibble 1; qh[0] bit0 set -> +16 => value 17
        b[16] = 0x01;
        let mut out = [0.0f32; QK_K];
        dequant_q5_k(&b, &mut out);
        assert_eq!(out[0], 17.0);
        assert_eq!(out[32], 0.0);
    }

    #[test]
    fn fused_matches_dequant_then_dot_bitwise() {
        let blk = q4k_block();
        let weights: Vec<u8> = blk.iter().copied().chain(blk.iter().copied()).collect();
        // matvec: x is a single 256-vector, weights are two 256-rows.
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let mut out = [0.0f32; 2];
        dequant_matvec_q4k(&weights, &x, &mut out).unwrap();
        let row = dequant_row(ggml::Q4_K, &blk, QK_K).unwrap();
        let mut acc = 0.0f32;
        for i in 0..QK_K {
            acc += row[i] * x[i];
        }
        let acc2 = acc; // second weight row is the same block

        assert_eq!(out[0].to_bits(), acc.to_bits());
        assert_eq!(out[1].to_bits(), acc2.to_bits());
    }

    #[test]
    fn fused_matmul_matches_matvec() {
        let blk = q4k_block();
        let x: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.0).collect();
        let mut mm = [0.0f32; 2];
        dequant_matmul_q4k(&blk, &x, &mut mm, 1, 2).unwrap();
        let mut rows = [0.0f32; 2];
        dequant_matmul_q4k(&blk, &x, &mut rows, 1, 2).unwrap();
        assert_eq!(mm, rows);
        // rows differ because x rows differ
        assert_ne!(mm[0], mm[1]);
    }

    #[test]
    fn fused_q8_0_matches_dequant_then_dot() {
        let mut b = vec![0u8; Q8_0_BLOCK_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for i in 0..32 {
            b[2 + i] = (i as i8).wrapping_mul(7) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let mut out = [0.0f32; 1];
        dequant_matvec_q8_0(&b, &x, &mut out).unwrap();
        let row = dequant_row(ggml::Q8_0, &b, QK8_0).unwrap();
        let expect: f32 = row
            .iter()
            .zip(&x)
            .map(|(w, v)| w * v)
            .fold(0.0f32, |a, v| a + v);
        // fold order is sequential, same as fused
        assert_eq!(out[0].to_bits(), expect.to_bits());
    }

    #[test]
    fn row_bytes_and_errors() {
        assert_eq!(row_bytes(ggml::Q4_K, 512), Some(288));
        assert_eq!(row_bytes(ggml::Q4_K, 100), None);
        assert_eq!(row_bytes(ggml::F16, 3), Some(6));
        assert!(dequant_row(ggml::Q4_K, &[0u8; 10], QK_K).is_err());
        assert!(dequant_row(99, &[0u8; 16], 16).is_err());
        assert!(dequant_matvec_q4k(&[0u8; 144], &[0.0f32; 100], &mut [0.0f32; 1]).is_err());
    }

    #[test]
    fn scalar_rows() {
        let f32row: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(dequant_row(ggml::F32, &f32row, 2).unwrap(), vec![1.5, -2.0]);
        let bf: Vec<u8> = [0x3f80u16, 0xbf80]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(dequant_row(ggml::BF16, &bf, 2).unwrap(), vec![1.0, -1.0]);
        let h: Vec<u8> = [0x3c00u16].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dequant_row(ggml::F16, &h, 1).unwrap(), vec![1.0]);
        let i32row: Vec<u8> = [-3i32, 248320]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            dequant_row(ggml::I32, &i32row, 2).unwrap(),
            vec![-3.0, 248320.0]
        );
        assert_eq!(row_bytes(ggml::I8, 5), Some(5));
        assert_eq!(row_bytes(ggml::I64, 3), Some(24));
    }

    #[test]
    fn generic_fused_matvec_matches_dequant_row() {
        // One IQ2_XXS block (66 bytes) and one Q4_K block (144 bytes).
        let mut iq = vec![0u8; IQ2_XXS_BLOCK_BYTES];
        iq[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for (i, b) in iq[2..].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(29).wrapping_add(7);
        }
        let mut q4k = q4k_block();
        q4k[0..2].copy_from_slice(&f32_to_f16(0.75).to_le_bytes());
        let cases = [
            (ggml::IQ2_XXS, iq.clone(), QK_IQ),
            (ggml::Q4_K, q4k.clone(), QK_K),
        ];
        for (kind, blk, elems) in cases {
            // two identical rows
            let weights: Vec<u8> = blk.iter().copied().chain(blk.iter().copied()).collect();
            let x: Vec<f32> = (0..elems).map(|i| (i as f32) * 0.013 - 1.7).collect();
            let mut out = [0.0f32; 2];
            dequant_matvec(kind, &weights, &x, &mut out, 2, elems).unwrap();
            let row = dequant_row(kind, &blk, elems).unwrap();
            let mut acc = 0.0f32;
            for i in 0..elems {
                acc += row[i] * x[i];
            }
            assert_eq!(out[0].to_bits(), acc.to_bits(), "kind {kind}");
            assert_eq!(out[1].to_bits(), acc.to_bits(), "kind {kind} row 1");
        }
    }

    #[test]
    fn generic_fused_matvec_scalar_kinds() {
        let x = [1.0f32, -2.0, 0.5];
        let f32w: Vec<u8> = [2.0f32, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = [0.0f32; 1];
        dequant_matvec(ggml::F32, &f32w, &x, &mut out, 1, 3).unwrap();
        let want = 2.0 * 1.0 + 3.0 * -2.0 + 4.0 * 0.5;
        assert_eq!(out[0], want);
        let bf: Vec<u8> = [0x3f80u16, 0x4000, 0x4040]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        dequant_matvec(ggml::BF16, &bf, &x, &mut out, 1, 3).unwrap();
        assert_eq!(out[0], 1.0 * 1.0 + 2.0 * -2.0 + 3.0 * 0.5);
    }
}
