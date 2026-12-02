//! Gradient unscaling for automatic mixed precision.

use crate::CTensor;

unsafe extern "C" {
    pub fn at_amp_unscale_gradients(
        parameters: *const *mut CTensor,
        count: usize,
        inverse_scale: f32,
    ) -> i32;
    pub fn at__amp_non_finite_check_and_unscale(
        t: *mut CTensor,
        found_inf: *mut CTensor,
        inf_scale: *mut CTensor,
    );
}
