pub mod attention;
pub mod backend;
pub mod dory;
mod gdn;
pub mod hadamard;
mod kq_fma;
mod lfm3;
pub mod ops;
pub mod quant;
pub use ops::Ops;

pub fn probe_client() -> cubecl_runtime::client::Client {
    use cubecl_runtime::runtime::Runtime as RuntimeTrait;
    type Rt = cubecl::wgpu::WgpuRuntime<cubecl::wgpu::AutoCompiler>;
    <Rt as RuntimeTrait>::client(&cubecl::wgpu::WgpuDevice::default())
}
