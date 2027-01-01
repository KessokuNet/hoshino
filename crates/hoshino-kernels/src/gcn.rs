//! The GCN instructions gfx803 has and cubecl has no op for.
//!
//! gfx8 has no int8 dot product, so an integer dot is built out of `v_mad_i32_i24`: two 8-bit
//! weight rows travel in one 24-bit operand (`w0 + (w1 << 16)`) and one instruction produces both
//! products. Each function here is one instruction; `cubecl-cpp`'s HIP backend turns the asm string
//! into a call to a `__device__` helper of the same name, so this is plain cube code everywhere
//! else.

use cubecl::prelude::*;

/// `a * b + c` with 24-bit signed `a` and `b`, one instruction.
#[cube]
pub fn mad24(a: i32, b: i32, c: i32) -> i32 {
    let out: i32;
    gpu_asm!(
        "hin_mad24({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) b, c = in(_) c, out = out(_) out,
        options(nomem),
    );
    out
}

/// The same, accumulating into `c` in place.
#[cube]
pub fn mad24_acc(a: i32, b: i32, c: i32) -> i32 {
    let out: i32;
    gpu_asm!(
        "hin_mad24_acc({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) b, c = in(_) c, out = out(_) out,
        options(nomem),
    );
    out
}

/// The sum of the absolute differences of four byte pairs, plus `c`.
#[cube]
pub fn sad_u8(a: u32, b: u32, c: i32) -> i32 {
    let out: i32;
    gpu_asm!(
        "hin_sad_u8({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) b, c = in(_) c, out = out(_) out,
        options(nomem),
    );
    out
}

/// `width` bits of `a` from bit `offset`, sign extended.
#[cube]
pub fn bfe_i32(a: i32, offset: i32, width: i32) -> i32 {
    let out: i32;
    gpu_asm!(
        "hin_bfe_i32({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) offset, c = in(_) width, out = out(_) out,
        options(nomem),
    );
    out
}

/// `width` bits of `a` from bit `offset`, zero extended.
#[cube]
pub fn bfe_u32(a: u32, offset: i32, width: i32) -> i32 {
    let out: i32;
    gpu_asm!(
        "hin_bfe_u32({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) offset, c = in(_) width, out = out(_) out,
        options(nomem),
    );
    out
}

/// `(a << b) + c`, one instruction.
#[cube]
pub fn lshl_add_u32(a: u32, b: u32, c: u32) -> u32 {
    let out: u32;
    gpu_asm!(
        "hin_lshl_add_u32({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) b, c = in(_) c, out = out(_) out,
        options(nomem),
    );
    out
}

/// Four bytes chosen one per byte from two words, by the selectors in `c`.
#[cube]
pub fn perm(a: u32, b: u32, c: u32) -> u32 {
    let out: u32;
    gpu_asm!(
        "hin_perm({out}, {a}, {b}, {c})",
        a = in(_) a, b = in(_) b, c = in(_) c, out = out(_) out,
        options(nomem),
    );
    out
}

/// `i` rounded to the nearest int8, clamped to the format's range.
#[cube]
pub fn round_i8(v: f32) -> i32 {
    let scaled = f32::round(v);
    let clamped = f32::clamp(scaled, -127.0f32, 127.0f32);
    i32::cast_from(clamped)
}
