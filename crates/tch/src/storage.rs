use crate::{Result, TchError, Tensor};
use torch_sys::StorageHandle;

/// A reference-counted handle that keeps the underlying tensor storage alive.
pub struct Storage {
    pub(crate) handle: StorageHandle,
}

impl Tensor {
    pub fn f_storage(&self) -> Result<Storage> {
        // The Tensor owns the native handle for the entire call.
        let handle =
            unsafe { StorageHandle::from_tensor(self.c_tensor) }.map_err(TchError::Torch)?;
        Ok(Storage { handle })
    }

    pub fn storage(&self) -> Storage {
        self.f_storage().unwrap()
    }
}
