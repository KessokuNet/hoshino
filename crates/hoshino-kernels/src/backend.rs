//! SwiGLU. Vulkan launches the existing cube kernel; Flex has no cube runtime.

use burn::backend::{Dispatch, Flex, TensorMetadata, backend_extension, tensor::FloatTensor};
use burn::tensor::{DType, Tensor};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;

use crate::Ops;

#[backend_extension(Cube, Flex, Fusion, Remote)]
pub trait Backend: burn::backend::Backend {
    /// Output matches `gate`. Fusion defers this; the cube impl runs the kernel.
    #[fusion(dtype = gate, shape = gate)]
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self> {
        let activated = Self::float_mul(gate.clone(), Self::sigmoid(gate));
        Self::float_mul(activated, up)
    }
}

impl Backend for CubeBackend {
    fn swiglu(gate: FloatTensor<Self>, up: FloatTensor<Self>) -> FloatTensor<Self> {
        let _span = tracing::trace_span!("swiglu_kernel").entered();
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

impl Backend for Flex {}

/// Host entry. [`Dispatch`] picks the device the tensors are on.
pub fn swiglu(gate: Tensor<1>, up: Tensor<1>) -> Tensor<1> {
    let _span = tracing::trace_span!("swiglu").entered();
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

    #[test]
    fn swiglu_on_flex_matches_the_host_formula() {
        let device = Device::flex();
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

    #[test]
    #[ignore = "needs a Vulkan device"]
    fn flex_copy_matches_the_vulkan_kernel() {
        let flex = Device::flex();
        let vulkan = Device::vulkan(DeviceKind::DefaultDevice);
        let gate = [-2.0f32, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let up = [1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75];
        let on_flex = swiglu(
            Tensor::<1>::from_data(gate, &flex),
            Tensor::<1>::from_data(up, &flex),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("flex f32");
        let on_vulkan = swiglu(
            Tensor::<1>::from_data(gate, &flex).to_device(&vulkan),
            Tensor::<1>::from_data(up, &flex).to_device(&vulkan),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("vulkan f32");
        for (a, b) in on_flex.iter().zip(on_vulkan) {
            assert!((a - b).abs() < 1e-5, "flex {a} vulkan {b}");
        }
    }
}
