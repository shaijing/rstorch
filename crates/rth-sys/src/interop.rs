use crate::{CIValue, CTensor};
use libc::{c_char, c_void};

#[repr(C)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut Self)>,
}

#[repr(C)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut Self)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

type OpCallback =
    unsafe extern "C" fn(*mut c_void, *const *mut CIValue, usize, *mut c_void, *mut c_void) -> bool;
type ResultSink = unsafe extern "C" fn(*mut c_void, *mut CIValue) -> bool;
type Release = unsafe extern "C" fn(*mut c_void);

unsafe extern "C" {
    pub fn at_to_dlpack(t: *mut CTensor) -> *mut DLManagedTensor;
    pub fn at_to_dlpack_versioned(t: *mut CTensor) -> *mut DLManagedTensorVersioned;
    pub fn at_from_dlpack(t: *mut DLManagedTensor) -> *mut CTensor;
    pub fn at_from_dlpack_versioned(t: *mut DLManagedTensorVersioned) -> *mut CTensor;
    pub fn at_release_dlpack(t: *mut DLManagedTensor);
    pub fn at_release_dlpack_versioned(t: *mut DLManagedTensorVersioned);
    pub fn at_register_rust_operator(
        schema: *const c_char,
        context: *mut c_void,
        callback: OpCallback,
        release: Release,
    ) -> *mut c_void;
    pub fn at_unregister_rust_operator(handle: *mut c_void);
    pub fn at_operator_append_value(
        output: *mut c_void,
        value: *mut CIValue,
        error: *mut c_void,
    ) -> bool;
    pub fn at_call_operator(
        name: *const c_char,
        overload: *const c_char,
        args: *const *mut CIValue,
        count: usize,
        output: *mut c_void,
        append: ResultSink,
    );
}
