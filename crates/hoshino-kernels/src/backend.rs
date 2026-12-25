//! SwiGLU as a Burn cube op over the existing f32 kernel.
//!
//! Fusion and autotune stay off. Together they still return the wrong token on
//! a second cached Vulkan forward (tracel-ai/burn#5257), which is this engine's
//! decode shape. Fusion alone does not rewrite these hand-launched kernels, so
//! it would not change their speed either.

use burn::backend::{Dispatch, TensorMetadata, backend_extension, tensor::FloatTensor};
use burn::tensor::{DType, Tensor};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;

use crate::Ops;

#[backend_extension(Cube)]
pub trait Backend: burn::backend::Backend {
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl Backend for CubeBackend {
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self> {
        // A narrower dtype would read past the f32 words this kernel indexes.
        assert_eq!(gate.dtype, DType::F32, "swiglu kernel reads f32 words");
        assert_eq!(up.dtype, DType::F32, "swiglu kernel reads f32 words");
        gate.assert_is_on_same_device(&up);

        let gate = into_contiguous(gate);
        let up = into_contiguous(up);
        let shape = gate.shape();
        let n = shape.num_elements();
        assert_eq!(
            n,
            up.shape().num_elements(),
            "swiglu inputs must have the same number of elements"
        );

        let handle = gate.client.empty(n * gate.dtype.size());
        let out = CubeTensor::new_contiguous(
            gate.client.clone(),
            gate.device.clone(),
            shape,
            handle,
            gate.dtype,
        );
        // Slice kernel: the launch takes handles, not Burn's `TensorArg`.
        Ops::swiglu(&gate.client, &gate.handle, &up.handle, &out.handle, n);
        out
    }
}

/// Host entry. [`Dispatch`] picks the device the tensors are on.
pub fn swiglu(gate: Tensor<1>, up: Tensor<1>) -> Tensor<1> {
    let out = Dispatch::swiglu(gate.into_dispatch(), up.into_dispatch());
    Tensor::from_dispatch(out)
}

#[cfg(test)]
mod tests {
    use super::swiglu;
    use burn::tensor::{Device, DeviceKind, Tensor};

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn swiglu_matches_the_host_formula() {
        let device = Device::vulkan(DeviceKind::DefaultDevice);
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let got = swiglu(
            Tensor::<1>::from_data(gate, &device),
            Tensor::<1>::from_data(up, &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32 buffer");

        for ((g, u), y) in gate.iter().zip(up).zip(got) {
            let expect = g * (1.0 / (1.0 + (-g).exp())) * u;
            assert!(
                (y - expect).abs() < 1e-5,
                "swiglu({g}, {u}) = {y}, host {expect}"
            );
        }
    }

    /// Same kernel, launched by Burn's CPU device. Host RAM is where a KV
    /// window that does not fit in VRAM has to live.
    #[test]
    fn swiglu_on_cpu_matches_the_host_formula() {
        let device = Device::cpu();
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let got = swiglu(
            Tensor::<1>::from_data(gate, &device),
            Tensor::<1>::from_data(up, &device),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32 buffer");

        for ((g, u), y) in gate.iter().zip(up).zip(got) {
            let expect = g * (1.0 / (1.0 + (-g).exp())) * u;
            assert!(
                (y - expect).abs() < 1e-5,
                "swiglu({g}, {u}) = {y}, host {expect}"
            );
        }
    }
}
