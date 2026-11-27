use crate::{Result, Tensor};
use torch_sys::{at_storage_free, at_tensor_storage, C_storage};

/// A reference-counted handle to the storage underlying a tensor.
pub struct Storage {
    pub(super) handle: *const C_storage,
}

impl Tensor {
    /// Returns a handle that keeps the underlying storage alive.
    pub fn f_storage(&self) -> Result<Storage> {
        let handle = unsafe_torch_err!(at_tensor_storage(self.c_tensor));
        Ok(Storage { handle })
    }

    pub fn storage(&self) -> Storage {
        self.f_storage().unwrap()
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        unsafe { at_storage_free(self.handle) };
    }
}
