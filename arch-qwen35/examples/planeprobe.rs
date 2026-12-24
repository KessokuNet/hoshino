use cubecl::prelude::*;
use cubecl_runtime::client::Client;
use cubecl_runtime::runtime::Runtime as _;

#[cube(launch)]
pub fn sum_kernel(out: &mut [f32]) {
    let v = 1.0f32;
    let s = plane_sum(v);
    if UNIT_POS_X == 0u32 {
        out[CUBE_POS_X as usize] = s;
    }
}

fn main() {
    type Rt = cubecl::wgpu::WgpuRuntime<cubecl::wgpu::AutoCompiler>;
    let c: Client = <Rt as cubecl_runtime::runtime::Runtime>::client(&cubecl::wgpu::WgpuDevice::default());
    let out = c.empty(4 * 4);
    unsafe {
        sum_kernel::launch(&c, CubeCount::Static(1,1,1), CubeDim::new_1d(64),
            BufferArg::from_raw_parts(out.clone(), 4));
    }
    let b = c.read_one(out).unwrap();
    let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    println!("plane_sum result = {:?}", v);
}
