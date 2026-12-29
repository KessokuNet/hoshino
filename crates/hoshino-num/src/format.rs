//! One descriptor per GGML weight format.
//!
//! Kernels used to take a bare `ggml_type` number and re-derive the block size,
//! the words per block and the bytes per row from local constants (and callers
//! re-derived them a second time for launch lengths). [`QuantFormat`] names all
//! of that once: a tensor carries its format, and everything downstream asks it
//! instead of matching on magic numbers.
//!
//! The same idea as CubeK's `QuantScheme`, except the axis is GGML's own block
//! layouts (super-block scales/mins, 144/176/210-byte blocks) rather than the
//! tile-quant schemes that library implements.

use crate::blocks::{
    EQ1_BLOCK_BYTES, EQ2_BLOCK_BYTES, EQ3_BLOCK_BYTES, EQ4_BLOCK_BYTES, EQ6_BLOCK_BYTES,
    EQ8_BLOCK_BYTES, IQ1_S_BLOCK_BYTES, IQ1_M_BLOCK_BYTES, IQ2_S_BLOCK_BYTES, IQ2_XS_BLOCK_BYTES, IQ2_XXS_BLOCK_BYTES,
    IQ3_S_BLOCK_BYTES, IQ3_XXS_BLOCK_BYTES, IQ4_NL_BLOCK_BYTES, IQ4_XS_BLOCK_BYTES,
    P5_1_BLOCK_BYTES, PQ2_0_BLOCK_BYTES, PQ2_0M_BLOCK_BYTES, Q2_0_BLOCK_BYTES, Q4_0_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_EQ, QK_IQ, QK_K,
    QK_P5_1, QK_PQ2_0, QK_PQ2_0M, QK_T3_2, QK_U27_1, QK_U81_1, QK2_0, QK4_0, QK4_NL, QK8_0,
    T3_2_BLOCK_BYTES, U27_1_BLOCK_BYTES, U81_1_BLOCK_BYTES, ggml,
};

/// A packed weight format: `ggml_type` id, name, and its block geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantFormat {
    /// `ggml_type` id as stored in the GGUF tensor table.
    pub kind: u32,
    /// Name GGUF and `ggml_type_name` use (`Q4_K`).
    pub name: &'static str,
    /// Elements per block; 1 for the scalar formats.
    pub block_elems: usize,
    /// Packed bytes per block; bytes per element for the scalar formats.
    pub block_bytes: usize,
}

impl QuantFormat {
    pub const F32: Self = Self::new(ggml::F32, "F32", 1, 4);
    pub const F16: Self = Self::new(ggml::F16, "F16", 1, 2);
    pub const BF16: Self = Self::new(ggml::BF16, "BF16", 1, 2);
    pub const Q4_0: Self = Self::new(ggml::Q4_0, "Q4_0", QK4_0, Q4_0_BLOCK_BYTES);
    pub const Q8_0: Self = Self::new(ggml::Q8_0, "Q8_0", QK8_0, Q8_0_BLOCK_BYTES);
    pub const Q4_K: Self = Self::new(ggml::Q4_K, "Q4_K", QK_K, Q4_K_BLOCK_BYTES);
    pub const Q5_K: Self = Self::new(ggml::Q5_K, "Q5_K", QK_K, Q5_K_BLOCK_BYTES);
    pub const Q6_K: Self = Self::new(ggml::Q6_K, "Q6_K", QK_K, Q6_K_BLOCK_BYTES);
    pub const Q2_0: Self = Self::new(ggml::Q2_0, "Q2_0", QK2_0, Q2_0_BLOCK_BYTES);
    pub const PQ2_0: Self = Self::new(ggml::PQ2_0, "PQ2_0", QK_PQ2_0, PQ2_0_BLOCK_BYTES);
    /// TernaryNet routed-expert codecs. The matvec dequantizes on the device.
    pub const P5_1: Self = Self::new(ggml::P5_1, "P5_1", QK_P5_1, P5_1_BLOCK_BYTES);
    pub const U27_1: Self = Self::new(ggml::U27_1, "U27_1", QK_U27_1, U27_1_BLOCK_BYTES);
    pub const T3_2: Self = Self::new(ggml::T3_2, "T3_2", QK_T3_2, T3_2_BLOCK_BYTES);
    pub const U81_1: Self = Self::new(ggml::U81_1, "U81_1", QK_U81_1, U81_1_BLOCK_BYTES);
    /// Magnitude Elastic trellis. The host oracle decodes these. The device
    /// matvec does not run them yet.
    pub const EQ1: Self = Self::new(ggml::EQ1, "EQ1", QK_EQ, EQ1_BLOCK_BYTES);
    pub const EQ2: Self = Self::new(ggml::EQ2, "EQ2", QK_EQ, EQ2_BLOCK_BYTES);
    pub const EQ3: Self = Self::new(ggml::EQ3, "EQ3", QK_EQ, EQ3_BLOCK_BYTES);
    pub const EQ4: Self = Self::new(ggml::EQ4, "EQ4", QK_EQ, EQ4_BLOCK_BYTES);
    pub const EQ6: Self = Self::new(ggml::EQ6, "EQ6", QK_EQ, EQ6_BLOCK_BYTES);
    pub const EQ8: Self = Self::new(ggml::EQ8, "EQ8", QK_EQ, EQ8_BLOCK_BYTES);
    /// IQ4_NL. The device matvec reads the n-gram table from a device buffer.
    pub const IQ4_NL: Self = Self::new(ggml::IQ4_NL, "IQ4_NL", QK4_NL, IQ4_NL_BLOCK_BYTES);
    /// IQ2/IQ3/IQ1/IQ4 family. The device matvec reads the grid table from a device buffer.
    pub const IQ2_XXS: Self = Self::new(ggml::IQ2_XXS, "IQ2_XXS", QK_IQ, IQ2_XXS_BLOCK_BYTES);
    pub const IQ2_XS: Self = Self::new(ggml::IQ2_XS, "IQ2_XS", QK_IQ, IQ2_XS_BLOCK_BYTES);
    pub const IQ2_S: Self = Self::new(ggml::IQ2_S, "IQ2_S", QK_IQ, IQ2_S_BLOCK_BYTES);
    pub const IQ3_XXS: Self = Self::new(ggml::IQ3_XXS, "IQ3_XXS", QK_IQ, IQ3_XXS_BLOCK_BYTES);
    pub const IQ3_S: Self = Self::new(ggml::IQ3_S, "IQ3_S", QK_IQ, IQ3_S_BLOCK_BYTES);
    pub const IQ1_S: Self = Self::new(ggml::IQ1_S, "IQ1_S", QK_IQ, IQ1_S_BLOCK_BYTES);
    pub const IQ1_M: Self = Self::new(ggml::IQ1_M, "IQ1_M", QK_IQ, IQ1_M_BLOCK_BYTES);
    pub const IQ4_XS: Self = Self::new(ggml::IQ4_XS, "IQ4_XS", QK_IQ, IQ4_XS_BLOCK_BYTES);
    /// KV-cache codec. Absent from [`Self::from_kind`]: a model weight of this
    /// type is not a matvec the kernels can run.
    pub const PQ2_0M: Self = Self::new(ggml::PQ2_0M, "PQ2_0M", QK_PQ2_0M, PQ2_0M_BLOCK_BYTES);

    pub const fn new(
        kind: u32,
        name: &'static str,
        block_elems: usize,
        block_bytes: usize,
    ) -> Self {
        Self {
            kind,
            name,
            block_elems,
            block_bytes,
        }
    }

    /// The format for a `ggml_type` id understood by the kernels.
    pub const fn from_kind(kind: u32) -> Option<Self> {
        match kind {
            ggml::F32 => Some(Self::F32),
            ggml::F16 => Some(Self::F16),
            ggml::BF16 => Some(Self::BF16),
            ggml::Q4_0 => Some(Self::Q4_0),
            ggml::Q8_0 => Some(Self::Q8_0),
            ggml::Q4_K => Some(Self::Q4_K),
            ggml::Q5_K => Some(Self::Q5_K),
            ggml::Q6_K => Some(Self::Q6_K),
            ggml::Q2_0 => Some(Self::Q2_0),
            ggml::PQ2_0 => Some(Self::PQ2_0),
            ggml::P5_1 => Some(Self::P5_1),
            ggml::U27_1 => Some(Self::U27_1),
            ggml::T3_2 => Some(Self::T3_2),
            ggml::U81_1 => Some(Self::U81_1),
            ggml::EQ1 => Some(Self::EQ1),
            ggml::EQ2 => Some(Self::EQ2),
            ggml::EQ3 => Some(Self::EQ3),
            ggml::EQ4 => Some(Self::EQ4),
            ggml::EQ6 => Some(Self::EQ6),
            ggml::EQ8 => Some(Self::EQ8),
            ggml::IQ4_NL => Some(Self::IQ4_NL),
            ggml::IQ2_XXS => Some(Self::IQ2_XXS),
            ggml::IQ2_XS => Some(Self::IQ2_XS),
            ggml::IQ2_S => Some(Self::IQ2_S),
            ggml::IQ3_XXS => Some(Self::IQ3_XXS),
            ggml::IQ3_S => Some(Self::IQ3_S),
            ggml::IQ1_S => Some(Self::IQ1_S),
            ggml::IQ1_M => Some(Self::IQ1_M),
            ggml::IQ4_XS => Some(Self::IQ4_XS),
            _ => None,
        }
    }

    /// Whether the format packs several elements into a block.
    pub const fn is_block(&self) -> bool {
        self.block_elems > 1
    }

    /// Blocks (or elements, for scalar formats) in one output row.
    pub const fn blocks_per_row(&self, in_dim: usize) -> usize {
        in_dim / self.block_elems
    }

    /// Packed bytes in one output row.
    pub const fn row_bytes(&self, in_dim: usize) -> usize {
        self.blocks_per_row(in_dim) * self.block_bytes
    }

    /// 32-bit words in one output row: the kernels read weights a word at a time.
    pub const fn row_words(&self, in_dim: usize) -> usize {
        self.row_bytes(in_dim).div_ceil(4)
    }

    /// 16-byte vectors in one output row, for formats whose blocks are aligned.
    pub const fn row_vectors(&self, in_dim: usize) -> usize {
        self.row_bytes(in_dim) / 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_the_block_layouts() {
        assert_eq!(QuantFormat::Q4_K.row_bytes(2560), 10 * 144);
        assert_eq!(QuantFormat::Q5_K.row_bytes(2560), 10 * 176);
        assert_eq!(QuantFormat::Q6_K.row_bytes(2560), 10 * 210);
        assert_eq!(QuantFormat::Q4_K.row_words(2560), 360);
        assert_eq!(QuantFormat::Q6_K.row_words(2560), 525);
        assert_eq!(QuantFormat::Q4_K.row_vectors(2560), 90);
        assert_eq!(QuantFormat::Q6_K.row_vectors(2560), 131); // 2100 B floors to 131
        assert_eq!(QuantFormat::F32.row_bytes(2560), 10_240);
        assert_eq!(QuantFormat::PQ2_0.row_bytes(2560), 20 * 34);
        assert_eq!(QuantFormat::PQ2_0.block_elems, 128);
        assert_eq!(QuantFormat::Q2_0.row_bytes(4096), 64 * 18);
        assert_eq!(QuantFormat::Q2_0.block_elems, 64);
        assert!(!QuantFormat::F16.is_block());
        assert!(QuantFormat::Q8_0.is_block());
    }

    #[test]
    fn kinds_round_trip() {
        for fmt in [
            QuantFormat::F32,
            QuantFormat::F16,
            QuantFormat::BF16,
            QuantFormat::Q4_0,
            QuantFormat::Q8_0,
            QuantFormat::Q4_K,
            QuantFormat::Q5_K,
            QuantFormat::Q6_K,
            QuantFormat::Q2_0,
            QuantFormat::PQ2_0,
            QuantFormat::P5_1,
            QuantFormat::U27_1,
            QuantFormat::T3_2,
            QuantFormat::U81_1,
            QuantFormat::EQ1,
            QuantFormat::EQ2,
            QuantFormat::EQ3,
            QuantFormat::EQ4,
            QuantFormat::EQ6,
            QuantFormat::EQ8,
            QuantFormat::IQ4_NL,
        ] {
            assert_eq!(QuantFormat::from_kind(fmt.kind), Some(fmt));
        }
        assert_eq!(QuantFormat::from_kind(99), None);
        // Type 145 is the KV-cache codec. A weight of that type must not load.
        assert_eq!(QuantFormat::from_kind(QuantFormat::PQ2_0M.kind), None);
    }
}
