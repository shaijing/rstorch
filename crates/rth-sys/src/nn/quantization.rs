use crate::{CIValue, CTensor};

unsafe extern "C" {
    pub fn at_quantized_linear_prepack(weight: *mut CTensor, bias: *mut CTensor) -> *mut CIValue;
    pub fn at_quantized_linear(
        input: *mut CTensor,
        packed: *mut CIValue,
        scale: f64,
        zero_point: i64,
    ) -> *mut CTensor;
}
