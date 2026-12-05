//! Run AOTInductor `.pt2` model packages through LibTorch.
//!
//! Build the package ahead of time with PyTorch's
//! `torch._inductor.aoti_compile_and_package`. The Rust application loads the
//! compiled package and executes it without a Python runtime. The package must
//! match the deployed LibTorch build and target device.
//!
//! ```python
//! import torch
//!
//! class Model(torch.nn.Module):
//!     def forward(self, x):
//!         return x * 2
//!
//! exported = torch.export.export(Model(), (torch.ones(2, 4),))
//! torch._inductor.aoti_compile_and_package(exported, package_path="model.pt2")
//! ```
//!
//! ```no_run
//! use rth::{aot_inductor::AotiModel, Device, Kind, Tensor};
//!
//! # fn main() -> rth::Result<()> {
//! // SAFETY: this package comes from our build and contains compatible native code.
//! let mut model = unsafe { AotiModel::load("model.pt2")? };
//! let input = Tensor::ones([2, 4], (Kind::Float, Device::Cpu));
//! // SAFETY: the model was exported with one contiguous CPU float32 input of shape [2, 4].
//! let outputs = unsafe { model.run(&[input])? };
//! # let _ = outputs;
//! # Ok(())
//! # }
//! ```

use crate::{Result, RthError, Tensor, utils::with_native_file};
use rth_sys::aot_inductor as sys;
use std::borrow::Borrow;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr::NonNull;

/// An owned LibTorch runner for one model in an AOTInductor package.
#[derive(Debug)]
pub struct AotiModel {
    handle: NonNull<c_void>,
}

impl AotiModel {
    /// Loads the default model, named `model`, from a compiled `.pt2` package.
    ///
    /// # Safety
    ///
    /// The package must be trusted and contain native code compatible with the
    /// current LibTorch runtime and target device. Loading can execute native code.
    pub unsafe fn load(path: impl AsRef<Path>) -> Result<Self> {
        unsafe { Self::load_named(path, "model") }
    }

    /// Loads a selected model from a compiled `.pt2` package.
    ///
    /// # Safety
    ///
    /// The package must meet the requirements of [Self::load].
    pub unsafe fn load_named(path: impl AsRef<Path>, model_name: &str) -> Result<Self> {
        with_native_file(path.as_ref(), "load AOTInductor package from", |path| {
            let name = CString::new(model_name)?;
            let handle = unsafe_torch_err!(
                sys::at_aoti_package_load(path.as_ptr(), name.as_ptr()),
                format!("load AOTInductor model {model_name:?}")
            );
            let handle = NonNull::new(handle)
                .ok_or_else(|| RthError::Torch("LibTorch returned no AOTInductor model".into()))?;
            Ok(Self { handle })
        })
    }

    /// Executes the model with flattened tensor inputs and returns its flattened outputs.
    ///
    /// The order is the order established at export. For example, pass tensor
    /// leaves in order when the exported signature contains nested tuples.
    ///
    /// # Safety
    ///
    /// Inputs must satisfy the compiled model's input contract, including the
    /// count, order, device, dtype, shape constraints and strides. Compiled
    /// kernels may access memory directly without checking these constraints.
    pub unsafe fn run<T: Borrow<Tensor>>(&mut self, inputs: &[T]) -> Result<Vec<Tensor>> {
        let inputs: Vec<_> = inputs.iter().map(|input| input.borrow().as_ptr()).collect();
        let mut count = 0;
        let outputs = unsafe_torch_err!(
            sys::at_aoti_package_run(
                self.handle.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                &mut count
            ),
            "run AOTInductor model"
        );
        let outputs =
            Outputs(NonNull::new(outputs).ok_or_else(|| {
                RthError::Torch("LibTorch returned no AOTInductor outputs".into())
            })?);
        (0..count)
            .map(|index| {
                let tensor = unsafe_torch_err!(
                    sys::at_aoti_outputs_take(outputs.0.as_ptr(), index),
                    format!("take AOTInductor output {index}")
                );
                let tensor = NonNull::new(tensor)
                    .ok_or_else(|| RthError::Torch("LibTorch returned a null output".into()))?;
                Ok(unsafe { Tensor::from_ptr(tensor.as_ptr()) })
            })
            .collect()
    }
}

impl Drop for AotiModel {
    fn drop(&mut self) {
        unsafe { sys::at_aoti_package_free(self.handle.as_ptr()) }
    }
}

struct Outputs(NonNull<c_void>);

impl Drop for Outputs {
    fn drop(&mut self) {
        unsafe { sys::at_aoti_outputs_free(self.0.as_ptr()) }
    }
}
