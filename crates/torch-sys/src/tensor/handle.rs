//! Ownership of native Tensor objects returned by LibTorch.

use super::{at_free, at_new_tensor, at_shallow_clone, CTensor};
use std::ptr::NonNull;

/// Owns one native Tensor object. Shallow clones can share its storage.
#[derive(Debug)]
#[must_use]
pub struct TensorHandle(NonNull<CTensor>);

// This handle owns the heap-allocated C++ Tensor wrapper. Native tensor
// reference counts are thread-safe. Shared access to a Rust handle is not Sync.
unsafe impl Send for TensorHandle {}

impl TensorHandle {
    pub fn new() -> Result<Self, String> {
        let ptr = unsafe { at_new_tensor() };
        Self::checked_result(ptr)
    }

    /// Copies native-endian tensor data into owned CPU storage.
    /// Extra bytes after the requested shape are ignored.
    pub fn from_bytes(data: &[u8], shape: &[i64], kind: i32) -> Result<Self, String> {
        let ptr = unsafe {
            super::at_tensor_from_bytes(
                data.as_ptr(),
                data.len(),
                shape.as_ptr(),
                shape.len(),
                kind,
            )
        };
        Self::checked_result(ptr)
    }

    /// Moves a Rust buffer into CPU tensor storage without copying its elements.
    /// All native aliases share ownership of the allocation.
    /// The resulting storage cannot be resized.
    pub fn from_owned_vec<T: super::TensorElement>(
        data: Vec<T>,
        shape: &[i64],
    ) -> Result<Self, String> {
        unsafe extern "C" fn release<T>(owner: *mut libc::c_void) {
            // The owner is created with Box::into_raw below and transferred once.
            unsafe { drop(Box::from_raw(owner.cast::<Vec<T>>())) };
        }

        if data.is_empty() {
            return Self::from_bytes(&[], shape, T::KIND);
        }
        let mut owner = Box::new(data);
        let ptr = owner.as_mut_ptr().cast();
        let bytes = std::mem::size_of_val(owner.as_slice());
        let owner = Box::into_raw(owner).cast();
        let tensor = unsafe {
            super::at_tensor_from_owned_data(
                ptr,
                bytes,
                shape.as_ptr(),
                shape.len(),
                T::KIND,
                owner,
                release::<T>,
            )
        };
        Self::checked_result(tensor)
    }

    /// Constructs a zero-filled tensor using native dtype and device codes.
    pub fn zeros(shape: &[i64], kind: i32, device: i32) -> Result<Self, String> {
        let ptr = unsafe { super::at_tensor_zeros(shape.as_ptr(), shape.len(), kind, device) };
        Self::checked_result(ptr)
    }

    /// Copies initialized elements into owned CPU storage.
    ///
    /// # Safety
    /// Every byte of each element must be initialized, and the Rust element
    /// representation and width must match the supplied native dtype.
    pub unsafe fn from_elements<T>(data: &[T], shape: &[i64], kind: i32) -> Result<Self, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, kind)
    }

    /// Creates a tensor borrowing external memory.
    ///
    /// # Safety
    /// The pointer must be valid, aligned and writable on the selected device
    /// for the given shape, strides and dtype. The caller must keep the
    /// allocation live and prevent conflicting access until all tensors
    /// sharing the storage have been released.
    pub unsafe fn from_blob(
        data: *const u8,
        shape: &[i64],
        strides: &[i64],
        kind: i32,
        device: i32,
    ) -> Result<Self, String> {
        let ptr = unsafe {
            super::at_tensor_of_blob(
                data.cast(),
                shape.as_ptr(),
                shape.len(),
                strides.as_ptr(),
                strides.len(),
                kind,
                device,
            )
        };
        Self::checked_result(ptr)
    }

    pub fn copy_bytes(&self, dst: &mut [u8], numel: usize) -> Result<(), String> {
        unsafe { self.copy_into(dst.as_mut_ptr(), dst.len(), numel, -1) }
    }

    /// Copies data into a typed Rust buffer.
    ///
    /// # Safety
    /// The native dtype must match T's size and valid bit representations.
    pub unsafe fn copy_elements<T>(
        &self,
        dst: &mut [T],
        numel: usize,
        kind: i32,
    ) -> Result<(), String> {
        unsafe { self.copy_into(dst.as_mut_ptr().cast(), std::mem::size_of_val(dst), numel, kind) }
    }

    unsafe fn copy_into(
        &self,
        dst: *mut u8,
        bytes: usize,
        numel: usize,
        kind: i32,
    ) -> Result<(), String> {
        unsafe { super::at_tensor_copy_bytes(self.as_ptr(), dst, bytes, numel, kind) };
        Self::checked(())
    }

    /// Copies a slice of native scalar values into a one-dimensional CPU tensor.
    pub fn from_slice<T: super::TensorElement>(source: &[T]) -> Result<Self, String> {
        let len = i64::try_from(source.len()).map_err(|_| "tensor slice is too long")?;
        // TensorElement is sealed to types with the required representation.
        unsafe { Self::from_elements(source, &[len], T::KIND) }
    }

    /// Copies elements into a Rust slice with a matching scalar type.
    pub fn copy_slice<T: super::TensorElement>(
        &self,
        dst: &mut [T],
        count: usize,
    ) -> Result<(), String> {
        unsafe { self.copy_elements(dst, count, T::KIND) }
    }

    pub fn size(&self) -> Result<Vec<i64>, String> {
        self.dimensions(false)
    }

    pub fn stride(&self) -> Result<Vec<i64>, String> {
        self.dimensions(true)
    }

    fn dimensions(&self, stride: bool) -> Result<Vec<i64>, String> {
        let mut output = Vec::new();
        loop {
            let count = Self::checked(unsafe {
                super::at_tensor_dimensions(
                    self.as_ptr(),
                    stride.into(),
                    if output.is_empty() { std::ptr::null_mut() } else { output.as_mut_ptr() },
                    output.len(),
                )
            })?;
            if count <= output.len() {
                output.truncate(count);
                return Ok(output);
            }
            output.resize(count, 0);
        }
    }

    pub fn dim(&self) -> Result<usize, String> {
        Self::checked(unsafe { super::at_dim(self.as_ptr()) })
    }

    pub fn scalar_type(&self) -> Result<i32, String> {
        Self::checked(unsafe { super::at_scalar_type(self.as_ptr()) })
    }

    pub fn device(&self) -> Result<i32, String> {
        Self::checked(unsafe { crate::at_device(self.as_ptr()) })
    }

    pub fn defined(&self) -> Result<bool, String> {
        Self::checked(unsafe { super::at_defined(self.as_ptr()) } != 0)
    }

    pub fn is_contiguous(&self) -> Result<bool, String> {
        Self::checked(unsafe { super::at_is_contiguous(self.as_ptr()) } != 0)
    }

    pub fn is_sparse(&self) -> Result<bool, String> {
        Self::checked(unsafe { super::at_is_sparse(self.as_ptr()) } != 0)
    }

    pub fn is_mkldnn(&self) -> Result<bool, String> {
        Self::checked(unsafe { super::at_is_mkldnn(self.as_ptr()) } != 0)
    }

    pub fn requires_grad(&self) -> Result<bool, String> {
        Self::checked(unsafe { crate::at_requires_grad(self.as_ptr()) } != 0)
    }

    pub fn double_value(&self, index: &[i64]) -> Result<f64, String> {
        let len = i32::try_from(index.len()).map_err(|_| "too many tensor indices")?;
        Self::checked(unsafe {
            super::at_double_value_at_indexes(self.as_ptr(), index.as_ptr(), len)
        })
    }

    pub fn int64_value(&self, index: &[i64]) -> Result<i64, String> {
        let len = i32::try_from(index.len()).map_err(|_| "too many tensor indices")?;
        Self::checked(unsafe {
            super::at_int64_value_at_indexes(self.as_ptr(), index.as_ptr(), len)
        })
    }

    pub fn data_ptr(&self) -> Result<*mut libc::c_void, String> {
        Self::checked(unsafe { super::at_data_ptr(self.as_ptr()) })
    }

    pub fn get(&self, index: i32) -> Result<Self, String> {
        Self::checked_result(unsafe { super::at_get(self.as_ptr(), index) })
    }

    pub fn copy_from(&mut self, source: &Self) -> Result<(), String> {
        unsafe { super::at_copy_(self.as_ptr(), source.as_ptr()) };
        Self::checked(())
    }

    fn checked<T>(value: T) -> Result<T, String> {
        crate::take_last_error().map_or(Ok(value), Err)
    }

    pub fn shallow_clone(&self) -> Result<Self, String> {
        let ptr = unsafe { at_shallow_clone(self.as_ptr()) };
        Self::checked_result(ptr)
    }

    pub(crate) fn checked_result(ptr: *mut CTensor) -> Result<Self, String> {
        if let Some(error) = crate::take_last_error() {
            if !ptr.is_null() {
                unsafe { at_free(ptr) };
            }
            return Err(error);
        }
        if ptr.is_null() {
            return Err("LibTorch returned a null tensor handle".into());
        }
        Ok(unsafe { Self::from_raw(ptr) })
    }

    /// Returns the native TensorImpl identity for this live handle.
    pub fn identity(&self) -> usize {
        unsafe { super::at_tensor_identity(self.as_ptr()) }
    }

    /// Takes ownership of the native Tensor wrapper.
    ///
    /// # Safety
    /// The pointer must be non-null, uniquely owned, and allocated by the
    /// LibTorch bridge. No other owner may release the wrapper.
    pub unsafe fn from_raw(ptr: *mut CTensor) -> Self {
        Self(NonNull::new(ptr).expect("LibTorch returned a null tensor handle"))
    }

    /// Takes ownership of a null-terminated, malloc-allocated list of
    /// uniquely owned native Tensor wrappers.
    ///
    /// # Safety
    /// The array must be non-null and valid through its null terminator. Every
    /// non-null element must satisfy the requirements of [Self::from_raw].
    pub unsafe fn from_raw_list(list: *mut *mut CTensor) -> Vec<Self> {
        assert!(!list.is_null(), "LibTorch returned a null tensor list");

        struct List {
            start: *mut *mut CTensor,
            next: *mut *mut CTensor,
        }

        impl List {
            fn pop(&mut self) -> Option<TensorHandle> {
                let ptr = unsafe { *self.next };
                if ptr.is_null() {
                    return None;
                }
                self.next = unsafe { self.next.add(1) };
                Some(unsafe { TensorHandle::from_raw(ptr) })
            }
        }

        impl Drop for List {
            fn drop(&mut self) {
                while self.pop().is_some() {}
                unsafe { libc::free(self.start.cast()) };
            }
        }

        let mut list = List { start: list, next: list };
        let mut handles = Vec::new();
        while let Some(handle) = list.pop() {
            handles.push(handle);
        }
        handles
    }

    /// Borrows this native handle without cloning it.
    #[inline]
    pub fn as_tensor_ref(&self) -> super::TensorRef<'_> {
        super::TensorRef::new(self.0, self)
    }

    /// Borrows the pointer while the handle is alive.
    pub fn as_ptr(&self) -> *mut CTensor {
        self.0.as_ptr()
    }

    /// Transfers ownership of the native wrapper to the caller.
    pub fn into_raw(self) -> *mut CTensor {
        let ptr = self.as_ptr();
        std::mem::forget(self);
        ptr
    }
}

impl Drop for TensorHandle {
    fn drop(&mut self) {
        unsafe { at_free(self.as_ptr()) };
    }
}
