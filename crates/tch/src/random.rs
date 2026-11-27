//! Random-number generation.

use crate::cuda::cuda_index;
use crate::{Device, Result, Tensor};
use torch_sys::*;

/// A LibTorch random-number generator that can be supplied to sampling operators.
pub struct Generator {
    pub(crate) handle: *mut C_generator,
}

impl Generator {
    /// Creates an independent generator seeded with `seed`.
    pub fn new(device: Device, seed: u64) -> Result<Self> {
        Self::create(device, seed, false)
    }

    /// Returns a handle to the shared default generator for `device`.
    pub fn default_for(device: Device) -> Result<Self> {
        Self::create(device, 0, true)
    }

    fn create(device: Device, seed: u64, default: bool) -> Result<Self> {
        let device = match device {
            Device::Cuda(index) => cuda_index(index)?,
            device => device.c_int(),
        };
        let handle = unsafe_torch_err!(at_generator_new(device, seed, i32::from(default)));
        Ok(Self { handle })
    }

    pub fn manual_seed(&mut self, seed: u64) -> Result<()> {
        unsafe_torch_err!(at_generator_seed(self.handle, seed));
        Ok(())
    }

    pub fn state(&self) -> Result<Tensor> {
        let c_tensor = unsafe_torch_err!(at_generator_get_state(self.handle));
        Ok(Tensor { c_tensor })
    }

    pub fn set_state(&mut self, state: &Tensor) -> Result<()> {
        unsafe_torch_err!(at_generator_set_state(self.handle, state.c_tensor));
        Ok(())
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        unsafe { at_generator_free(self.handle) };
    }
}

/// Sets the random seed used by torch.
pub fn manual_seed(seed: i64) {
    unsafe_torch!(torch_sys::at_manual_seed(seed))
}
