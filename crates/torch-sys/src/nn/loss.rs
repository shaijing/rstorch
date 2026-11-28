//! Neural-network loss functions exposed by the native bridge.

use crate::CTensor;
use libc::size_t;

unsafe extern "C" {
    pub fn at_linear_cross_entropy_chunked(
        input: *mut CTensor,
        weight: *mut CTensor,
        bias: *mut CTensor,
        target: *mut CTensor,
        class_weight: *mut CTensor,
        shape: *const i64,
        rank: size_t,
        chunk_size: i64,
        reduction: i64,
        ignore: i64,
        smoothing: f64,
    ) -> *mut CTensor;
}
