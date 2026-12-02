unsafe extern "C" {
    pub fn at_backend_determinism() -> i32;
    pub fn at_backend_set_determinism(flags: i32);
    pub fn at_backend_float32_matmul_precision() -> i32;
    pub fn at_backend_set_float32_matmul_precision(mode: i32);
    pub fn at_backend_float32_precision(backend: i32, op: i32) -> i32;
    pub fn at_backend_set_float32_precision(backend: i32, op: i32, precision: i32);
    pub fn at_backend_reduction_precision(bf16: bool) -> i32;
    pub fn at_backend_set_reduction_precision(bf16: bool, mode: i32);
    pub fn at_backend_allow_reduced_precision_sdpa() -> bool;
    pub fn at_backend_set_allow_reduced_precision_sdpa(allow: bool);
}
