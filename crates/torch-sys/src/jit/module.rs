//! TorchScript module loading and execution.

use super::ivalue::CIValue;
use crate::C_tensor;
use libc::{c_char, c_int, c_void, size_t};

#[repr(C)]
pub struct CModule_ {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn atm_load(filename: *const c_char) -> *mut CModule_;
    pub fn atm_load_on_device(filename: *const c_char, device: c_int) -> *mut CModule_;
    pub fn atm_load_str(data: *const c_char, sz: size_t) -> *mut CModule_;
    pub fn atm_load_str_on_device(data: *const c_char, sz: size_t, device: c_int) -> *mut CModule_;
    pub fn atm_forward(m: *mut CModule_, args: *const *mut C_tensor, n: c_int) -> *mut C_tensor;
    pub fn atm_forward_(m: *mut CModule_, args: *const *mut CIValue, n: c_int) -> *mut CIValue;
    pub fn atm_method(
        m: *mut CModule_,
        method_name: *const c_char,
        args: *const *mut C_tensor,
        n: c_int,
    ) -> *mut C_tensor;
    pub fn atm_method_(
        m: *mut CModule_,
        method_name: *const c_char,
        args: *const *mut CIValue,
        n: c_int,
    ) -> *mut CIValue;
    pub fn atm_create_class_(
        m: *mut CModule_,
        clz_name: *const c_char,
        args: *const *mut CIValue,
        n: c_int,
    ) -> *mut CIValue;
    pub fn atm_eval(m: *mut CModule_);
    pub fn atm_train(m: *mut CModule_);
    pub fn atm_free(m: *mut CModule_);
    pub fn atm_to(m: *mut CModule_, device: c_int, kind: c_int, non_blocking: bool);
    pub fn atm_save(m: *mut CModule_, filename: *const c_char);
    pub fn atm_named_parameters(
        m: *mut CModule_,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut C_tensor),
    );
}

/// Owns a native TorchScript module.
#[derive(Debug)]
pub struct ModuleHandle(*mut CModule_);

// LibTorch modules can be transferred and called through shared references.
unsafe impl Send for ModuleHandle {}
unsafe impl Sync for ModuleHandle {}

impl ModuleHandle {
    pub fn load(path: &std::ffi::CStr, device: Option<c_int>) -> Result<Self, String> {
        let handle = unsafe {
            match device {
                Some(device) => atm_load_on_device(path.as_ptr(), device),
                None => atm_load(path.as_ptr()),
            }
        };
        unsafe { Self::from_owned_ptr(handle) }
    }

    pub fn load_data(data: &[u8], device: Option<c_int>) -> Result<Self, String> {
        let ptr = data.as_ptr().cast();
        let handle = unsafe {
            match device {
                Some(device) => atm_load_str_on_device(ptr, data.len(), device),
                None => atm_load_str(ptr, data.len()),
            }
        };
        unsafe { Self::from_owned_ptr(handle) }
    }

    /// Takes ownership of a native result.
    ///
    /// # Safety
    /// A non-null pointer must be a newly owned module returned by the native bridge.
    pub unsafe fn from_owned_ptr(handle: *mut CModule_) -> Result<Self, String> {
        match crate::take_last_error() {
            Some(error) => Err(error),
            None if handle.is_null() => Err("LibTorch returned a null module handle".into()),
            None => Ok(Self(handle)),
        }
    }

    pub fn as_ptr(&self) -> *mut CModule_ {
        self.0
    }
}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        unsafe { atm_free(self.0) };
    }
}
