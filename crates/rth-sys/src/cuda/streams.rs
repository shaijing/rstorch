//! CUDA stream handles and operations.

use libc::{c_int, c_void};

#[repr(C)]
pub struct C_stream {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_cuda_stream_new(device: c_int, source: c_int, high_priority: c_int) -> *mut C_stream;
    pub fn at_cuda_stream_free(stream: *mut C_stream);
    pub fn at_cuda_stream_guard(stream: *mut C_stream) -> *mut c_void;
    pub fn at_cuda_stream_unguard(guard: *mut c_void);
    pub fn at_cuda_stream_query(stream: *mut C_stream) -> c_int;
    pub fn at_cuda_stream_synchronize(stream: *mut C_stream);
    pub fn at_cuda_stream_raw(stream: *mut C_stream) -> *mut c_void;
}

/// An owned CUDA stream handle.
pub struct StreamHandle(*mut C_stream);

impl StreamHandle {
    pub fn new(device: c_int, source: c_int, high_priority: bool) -> Result<Self, String> {
        let handle = unsafe { at_cuda_stream_new(device, source, i32::from(high_priority)) };
        checked(handle).and_then(|handle| {
            if handle.is_null() {
                Err("LibTorch returned a null stream handle".into())
            } else {
                Ok(Self(handle))
            }
        })
    }

    /// Takes ownership of a native c10 stream handle.
    ///
    /// # Safety
    /// The pointer must be non-null and allocated by a stream constructor
    /// in the native bridge. Ownership must be unique.
    pub unsafe fn from_raw(handle: *mut C_stream) -> Self {
        Self(handle)
    }

    pub fn as_ptr(&self) -> *mut C_stream {
        self.0
    }

    pub fn query(&self) -> Result<bool, String> {
        checked(unsafe { at_cuda_stream_query(self.0) } != 0)
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsafe { at_cuda_stream_synchronize(self.0) };
        checked(())
    }

    pub fn raw_handle(&self) -> Result<*mut c_void, String> {
        checked(unsafe { at_cuda_stream_raw(self.0) })
    }

    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T, String> {
        struct RestoreStream(*mut c_void);

        impl Drop for RestoreStream {
            fn drop(&mut self) {
                unsafe { at_cuda_stream_unguard(self.0) };
            }
        }

        let guard = checked(unsafe { at_cuda_stream_guard(self.0) })?;
        if guard.is_null() {
            return Err("LibTorch returned a null stream guard".into());
        }
        let _guard = RestoreStream(guard);
        Ok(f())
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        unsafe { at_cuda_stream_free(self.0) };
    }
}

pub(super) fn checked<T>(value: T) -> Result<T, String> {
    crate::take_last_error().map_or(Ok(value), Err)
}
