//! Core Tensor allocation, metadata, and data access.

use libc::{c_char, c_int, c_void, size_t};

/// Opaque C++ Tensor object. Rust uses this type only through FFI pointers.
#[repr(C)]
pub struct CTensor([u8; 0]);

unsafe extern "C" {
    pub(super) fn at_tensor_from_bytes(
        data: *const u8,
        data_len: size_t,
        dims: *const i64,
        ndims: size_t,
        kind: c_int,
    ) -> *mut CTensor;
    pub(super) fn at_tensor_from_owned_data(
        data: *mut c_void,
        data_len: size_t,
        dims: *const i64,
        ndims: size_t,
        kind: c_int,
        owner: *mut c_void,
        release: unsafe extern "C" fn(*mut c_void),
    ) -> *mut CTensor;
    pub(super) fn at_tensor_zeros(
        dims: *const i64,
        ndims: size_t,
        kind: c_int,
        device: c_int,
    ) -> *mut CTensor;
    pub(super) fn at_tensor_copy_bytes(
        value: *mut CTensor,
        dst: *mut u8,
        dst_len: size_t,
        numel: size_t,
        expected_kind: c_int,
    );
    pub(super) fn at_tensor_dimensions(
        value: *mut CTensor,
        use_stride: c_int,
        out: *mut i64,
        capacity: size_t,
    ) -> size_t;
    pub fn at_new_tensor() -> *mut CTensor;
    pub fn at_shallow_clone(arg: *mut CTensor) -> *mut CTensor;
    pub fn at_copy_(dst: *mut CTensor, src: *mut CTensor);
    pub fn at_data_ptr(arg: *mut CTensor) -> *mut c_void;
    pub fn at_defined(arg: *mut CTensor) -> c_int;
    pub fn at_is_sparse(arg: *mut CTensor) -> c_int;
    pub fn at_is_mkldnn(arg: *mut CTensor) -> c_int;
    pub fn at_is_contiguous(args: *mut CTensor) -> c_int;
    pub fn at_print(arg: *mut CTensor);
    pub fn at_to_string(arg: *mut CTensor, line_size: c_int) -> *mut c_char;
    pub fn at_dim(arg: *mut CTensor) -> size_t;
    pub fn at_get(arg: *mut CTensor, index: c_int) -> *mut CTensor;
    pub fn at_tensor_identity(arg: *const CTensor) -> usize;
    pub fn at_shape(arg: *mut CTensor, sz: *mut i64);
    pub fn at_stride(arg: *mut CTensor, sz: *mut i64);
    pub fn at_double_value_at_indexes(arg: *mut CTensor, idx: *const i64, idx_len: c_int) -> f64;
    pub fn at_int64_value_at_indexes(arg: *mut CTensor, idx: *const i64, idx_len: c_int) -> i64;
    pub fn at_free(arg: *mut CTensor);
    pub fn at_copy_data(
        arg: *mut CTensor,
        vs: *const c_void,
        numel: size_t,
        elt_size_in_bytes: size_t,
    );
    pub fn at_scalar_type(arg: *mut CTensor) -> c_int;
    pub fn at_tensor_of_data(
        vs: *const c_void,
        dims: *const i64,
        ndims: size_t,
        elt_size_in_bytes: size_t,
        kind: c_int,
    ) -> *mut CTensor;
    pub fn at_tensor_of_blob(
        vs: *const c_void,
        dims: *const i64,
        ndims: size_t,
        strides: *const i64,
        nstrides: size_t,
        kind: c_int,
        device: c_int,
    ) -> *mut CTensor;
}
