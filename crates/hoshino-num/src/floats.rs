//! Scalar float storage types used by GGML blocks: F16 and BF16 (via `half`)
//! and E4M3/E5M2 float8 (via `float8`). Each type is a bit-exact wrapper
//! around its on-disk representation with checked conversions to/from `f32`.

use half::{bf16 as half_bf16, f16 as half_f16};

/// IEEE binary16, stored little-endian in GGML blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct F16(pub u16);

impl F16 {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        half_f16::from_bits(self.0).to_f32()
    }
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        Self(half_f16::from_f32(value).to_bits())
    }
}

/// bfloat16, the top 16 bits of an IEEE binary32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct BF16(pub u16);

impl BF16 {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        half_bf16::from_bits(self.0).to_f32()
    }
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        Self(half_bf16::from_f32(value).to_bits())
    }
}

/// OCP/GGML E4M3 float8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct F8E4M3(pub u8);

impl F8E4M3 {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        float8::F8E4M3::from_bits(self.0).to_f32()
    }
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        Self(float8::F8E4M3::from_f32(value).to_bits())
    }
}

/// E5M2 float8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct F8E5M2(pub u8);

impl F8E5M2 {
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
    #[inline]
    pub const fn to_bits(self) -> u8 {
        self.0
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        float8::F8E5M2::from_bits(self.0).to_f32()
    }
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        Self(float8::F8E5M2::from_f32(value).to_bits())
    }
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    F16(bits).to_f32()
}

#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    F16::from_f32(value).to_bits()
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    BF16(bits).to_f32()
}

#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    BF16::from_f32(value).to_bits()
}

#[inline]
pub fn f8e4m3_to_f32(bits: u8) -> f32 {
    F8E4M3(bits).to_f32()
}

#[inline]
pub fn f32_to_f8e4m3(value: f32) -> u8 {
    F8E4M3::from_f32(value).to_bits()
}

#[inline]
pub fn f8e5m2_to_f32(bits: u8) -> f32 {
    F8E5M2(bits).to_f32()
}

#[inline]
pub fn f32_to_f8e5m2(value: f32) -> u8 {
    F8E5M2::from_f32(value).to_bits()
}

/// Little-endian F16 load at `off`, as f32.
#[inline]
pub fn f16_at(bytes: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

/// Little-endian BF16 load at `off`, as f32.
#[inline]
pub fn bf16_at(bytes: &[u8], off: usize) -> f32 {
    bf16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

/// Little-endian F32 load at `off`.
#[inline]
pub fn f32_at(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn f16_roundtrip() {
        for v in [0.0f32, 1.0, -2.5, 0.1, 65504.0] {
            assert_eq!(
                F16::from_f32(v).to_f32().to_bits(),
                half_f16::from_f32(v).to_f32().to_bits()
            );
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(F16::from_bits(0x3c00), F16(0x3c00));
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert_eq!(bf16_to_f32(0x7f80), f32::INFINITY);
        assert_eq!(f32_to_bf16(1.5), 0x3fc0);
    }

    #[test]
    fn f8_known_values() {
        assert_eq!(f32_to_f8e4m3(1.0), 0x38);
        assert_eq!(f8e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8e4m3_to_f32(0xb8), -1.0);
        assert_eq!(f8e4m3_to_f32(0x00), 0.0);
        assert_eq!(f32_to_f8e5m2(1.0), 0x3c);
        assert_eq!(f8e5m2_to_f32(0x3c), 1.0);
        assert_eq!(f8e5m2_to_f32(0xbc), -1.0);
        assert_eq!(f8e5m2_to_f32(0x7c), f32::INFINITY);
        assert!(f8e5m2_to_f32(0x7e).is_nan());
    }

    #[test]
    fn f8_roundtrip_exact_values() {
        for v in [0.0f32, 1.0, -1.0, 2.0, 0.5, -0.25] {
            assert_eq!(F8E4M3::from_f32(v).to_f32(), v);
            assert_eq!(F8E5M2::from_f32(v).to_f32(), v);
        }
    }
}
