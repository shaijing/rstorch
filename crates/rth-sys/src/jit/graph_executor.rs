//! TorchScript graph executor configuration.

use libc::c_int;

unsafe extern "C" {
    pub fn at_set_graph_executor_optimize(b: bool);
    pub fn atm_get_profiling_mode() -> c_int;
    pub fn atm_set_profiling_mode(profiling_mode: c_int);
    pub fn atm_fuser_cuda_set_enabled(enabled: bool);
    pub fn atm_fuser_cuda_is_enabled() -> bool;
    pub fn atm_set_tensor_expr_fuser_enabled(enabled: c_int);
    pub fn atm_get_tensor_expr_fuser_enabled() -> bool;
}
