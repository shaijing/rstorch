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
