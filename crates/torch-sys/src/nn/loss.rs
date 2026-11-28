//! Neural-network loss functions exposed by the native bridge.

use crate::C_tensor;
use libc::size_t;

unsafe extern "C" {
    pub fn at_linear_cross_entropy_chunked(
        input: *mut C_tensor,
        weight: *mut C_tensor,
        bias: *mut C_tensor,
        target: *mut C_tensor,
        class_weight: *mut C_tensor,
        shape: *const i64,
        rank: size_t,
        chunk_size: i64,
        reduction: i64,
        ignore: i64,
        smoothing: f64,
    ) -> *mut C_tensor;
}
