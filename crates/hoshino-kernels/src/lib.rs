pub mod attention;
pub mod backend;
pub mod dory;
mod eq_fma;
mod eq_group_fma;
#[cfg(feature = "rocm")]
pub mod gcn;
mod gdn;
pub mod hadamard;
mod kq_fma;
mod lfm3;
mod matmul_lds;
pub mod ops;
pub mod quant;
mod tile_gemm;
pub use ops::Ops;

/// Whether the big-tile Elastic prefill GEMM covers this shape.
pub fn eq_fma_covers(out_dim: usize, in_dim: usize) -> bool {
    eq_fma::covers(out_dim, in_dim)
}

/// Whether the all-experts EQ1 prefill GEMM covers this shape.
pub fn eq1_group_fma_covers(out_dim: usize, in_dim: usize) -> bool {
    eq_group_fma::covers(out_dim, in_dim)
}

/// Whether the tiled shared-memory prefill GEMM covers this shape and kind.
pub fn mm_lds_covers(kind: u32, out_dim: usize, in_dim: usize) -> bool {
    matmul_lds::covers(kind, out_dim, in_dim)
}

/// Launch the tiled shared-memory prefill GEMM.
pub use matmul_lds::launch as matmul_lds_launch;

/// Whether the register-blocked tile GEMM covers this shape and kind.
pub fn tile_gemm_covers(kind: u32, out_dim: usize, in_dim: usize) -> bool {
    tile_gemm::covers(kind, out_dim, in_dim)
}

/// Launch the register-blocked tile GEMM.
pub use tile_gemm::launch as tile_gemm_launch;

pub fn probe_client() -> cubecl_runtime::client::Client {
    use cubecl_runtime::runtime::Runtime as RuntimeTrait;
    type Rt = cubecl::wgpu::WgpuRuntime<cubecl::wgpu::AutoCompiler>;
    <Rt as RuntimeTrait>::client(&cubecl::wgpu::WgpuDevice::default())
}

/// The HIP client, for the checks that exercise GCN instructions wgpu cannot express.
#[cfg(feature = "rocm")]
pub fn hip_client() -> cubecl_runtime::client::Client {
    use cubecl_runtime::runtime::Runtime as RuntimeTrait;
    type Rt = cubecl::hip::HipRuntime;
    <Rt as RuntimeTrait>::client(&cubecl::hip::AmdDevice::default())
}
