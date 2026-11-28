//! Tensor storage handles.

use crate::C_tensor;

#[repr(C)]
pub struct C_storage {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_tensor_storage(tensor: *mut C_tensor) -> *const C_storage;
    pub fn at_storage_free(storage: *const C_storage);
}

/// An owned handle that keeps a tensor's native storage alive.
pub struct StorageHandle(*const C_storage);

impl StorageHandle {
    pub fn as_ptr(&self) -> *const C_storage {
        self.0
    }

    /// Takes a reference to the storage of a live tensor.
    ///
    /// # Safety
    /// `tensor` must point to a live LibTorch tensor for the duration of this call.
    pub unsafe fn from_tensor(tensor: *mut C_tensor) -> Result<Self, String> {
        let storage = unsafe { at_tensor_storage(tensor) };
        if let Some(error) = crate::take_last_error() {
            return Err(error);
        }
        if storage.is_null() {
            return Err("LibTorch returned a null storage handle".into());
        }
        Ok(Self(storage))
    }
}

impl Drop for StorageHandle {
    fn drop(&mut self) {
        unsafe { at_storage_free(self.0) };
    }
}
