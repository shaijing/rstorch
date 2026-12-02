//! Zero-copy DLPack transfers. Coordinate producer and consumer streams before
//! transferring accelerator storage.

use crate::{Result, RthError, Tensor};
use rth_sys::interop as ffi;
use std::{mem::ManuallyDrop, ptr::NonNull};

pub use ffi::{
    DLDataType, DLDevice, DLManagedTensor, DLManagedTensorVersioned, DLPackVersion, DLTensor,
};

macro_rules! managed_tensor {
    ($name:ident, $raw:ident, $import:ident, $export:ident, $release:ident, $method:ident) => {
        /// Owns a DLPack tensor and calls its producer deleter unless transferred.
        #[derive(Debug)]
        pub struct $name(NonNull<$raw>);

        impl $name {
            /// Takes the producer's managed tensor. A null pointer is rejected.
            ///
            /// # Safety
            /// A non-null pointer must be a valid, uniquely transferred DLPack
            /// handle with live metadata and storage. The producer must allow
            /// Tensor aliases and must run its deleter correctly on the thread
            /// that finally releases the storage. Coordinate stream access
            /// and overlapping writes with any external owners.
            pub unsafe fn from_raw(raw: *mut $raw) -> Result<Self> {
                NonNull::new(raw)
                    .map(Self)
                    .ok_or_else(|| RthError::Torch("null DLPack tensor".into()))
            }

            /// Borrows the raw pointer without transferring ownership.
            pub fn as_ptr(&self) -> *const $raw {
                self.0.as_ptr()
            }

            /// Transfers ownership to the consumer, which must eventually call the deleter.
            pub fn into_raw(self) -> *mut $raw {
                ManuallyDrop::new(self).0.as_ptr()
            }

            /// Imports the tensor. The producer is released even if import fails.
            pub fn into_tensor(self) -> Result<Tensor> {
                let raw = unsafe_torch_err!(ffi::$import(self.into_raw()));
                Ok(unsafe { Tensor::from_ptr(raw) })
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                unsafe { ffi::$release(self.0.as_ptr()) };
            }
        }

        impl Tensor {
            /// Exports a managed DLPack tensor sharing the underlying storage.
            pub fn $method(&self) -> Result<$name> {
                let raw = unsafe_torch_err!(ffi::$export(self.c_tensor));
                unsafe { $name::from_raw(raw) }
            }
        }
    };
}

managed_tensor!(
    DlpackTensor,
    DLManagedTensor,
    at_from_dlpack,
    at_to_dlpack,
    at_release_dlpack,
    to_dlpack
);
managed_tensor!(
    VersionedDlpackTensor,
    DLManagedTensorVersioned,
    at_from_dlpack_versioned,
    at_to_dlpack_versioned,
    at_release_dlpack_versioned,
    to_dlpack_versioned
);
