use crate::{Result, TchError, Tensor};
use torch_sys::StorageHandle;

/// A reference-counted handle that keeps the underlying tensor storage alive.
pub struct Storage {
    pub(crate) handle: StorageHandle,
}

impl Tensor {
    pub fn f_storage(&self) -> Result<Storage> {
        let handle = StorageHandle::from_tensor(self.handle()).map_err(TchError::Torch)?;
        Ok(Storage { handle })
    }

    pub fn storage(&self) -> Storage {
        self.f_storage().unwrap()
    }
}
