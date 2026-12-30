//! Device operations for the inference forward pass, grouped by role.
//!
//! Every module contributes `impl Ops` methods, so callers keep using
//! `Ops::name(...)` while each family of kernels lives next to its launches.
#![allow(clippy::too_many_arguments)]

mod attention;
mod gdn;
mod iq1s_mmq;
mod iq_mmq;
mod linear;
mod linear_legacy;
mod misc;
mod norm;
mod quant;

use cubecl::prelude::*;
use cubecl_runtime::server::Handle;

/// Rows computed by one 64-lane plane, packed in pairs so one activation read
/// feeds two weight rows.
pub(crate) const ROWS_PER_LANE: usize = 2;
/// A workgroup holds four planes (256 threads on a 64-lane wavefront).
pub(crate) const ROWS_PER_GROUP: usize = 4;
pub(crate) use linear::eq_tab;

/// Marker for the operation namespace; all methods live in the submodules.
pub struct Ops;

pub(crate) fn grid(n: usize) -> (CubeCount, CubeDim) {
    // Dispatch dimensions cap at 65535 workgroups, so spill blocks onto y.
    let blocks = n.div_ceil(256).max(1);
    let gx = blocks.min(65535);
    (
        CubeCount::Static(gx as u32, blocks.div_ceil(gx) as u32, 1),
        CubeDim::new_1d(256),
    )
}

/// Wrap a device handle as a bounded buffer argument.
pub(crate) fn arg(handle: &Handle, _len: usize) -> BufferArg {
    // cubecl derives the visible length from the handle size and element size;
    // kernels bound reads with runtime dimensions instead.
    BufferArg::Handle {
        handle: cubecl::frontend::BufferBinding::from(cubecl::frontend::TensorBinding {
            handle: handle.clone().binding(),
            strides: cubecl_zspace::Strides::new(&[1]),
            shape: cubecl_zspace::Shape::new([1]),
            tiling: cubecl_zspace::Tiling::UNTILED,
        }),
    }
}

#[cube]
pub(crate) fn clamp_row(row: usize, out_dim: usize) -> usize {
    if row < out_dim { row } else { out_dim - 1usize }
}
