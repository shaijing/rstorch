//! Random-number generation.

use crate::cuda::cuda_index;
use crate::{Device, Result, Tensor};
use torch_sys::{at_generator_get_state, at_generator_set_state, GeneratorHandle};

/// A LibTorch random-number generator that can be supplied to sampling operators.
pub struct Generator {
    pub(crate) handle: GeneratorHandle,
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
        let handle = GeneratorHandle::new(device, seed, default).map_err(crate::TchError::Torch)?;
        Ok(Self { handle })
    }

    pub fn manual_seed(&mut self, seed: u64) -> Result<()> {
        self.handle.manual_seed(seed).map_err(crate::TchError::Torch)
    }

    pub fn state(&self) -> Result<Tensor> {
        let c_tensor = unsafe_torch_err!(at_generator_get_state(self.handle.as_ptr()));
        Ok(Tensor { c_tensor })
    }

    pub fn set_state(&mut self, state: &Tensor) -> Result<()> {
        unsafe_torch_err!(at_generator_set_state(self.handle.as_ptr(), state.c_tensor));
        Ok(())
    }
}

/// Sets the random seed used by torch.
pub fn manual_seed(seed: i64) {
    torch_sys::random::manual_seed(seed).unwrap()
}
