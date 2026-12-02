//! LibTorch transform interpreters.

use crate::CTensor;
use libc::c_void;

unsafe extern "C" {
    pub fn at_func_push_vmap(size: i64, randomness: i32) -> i64;
    pub fn at_func_push_grad() -> i64;
    pub fn at_func_push_jvp() -> i64;
    pub fn at_func_push_functionalize(views: bool) -> i64;
    pub fn at_func_pop_layer();
    pub fn at_func_enter_dual() -> i64;
    pub fn at_func_exit_dual();
    pub fn at_func_enable_forward_grad() -> *mut c_void;
    pub fn at_func_restore_forward_grad(guard: *mut c_void);
    pub fn at_func_add_batch_dim(t: *mut CTensor, dim: i64, level: i64) -> *mut CTensor;
    pub fn at_func_remove_batch_dim(
        t: *mut CTensor,
        level: i64,
        size: i64,
        mapped: bool,
        dim: i64,
    ) -> *mut CTensor;
    pub fn at_func_grad_input(t: *mut CTensor, level: i64) -> *mut CTensor;
    pub fn at_func_unwrap_grad(t: *mut CTensor, level: i64) -> *mut CTensor;
    pub fn at_func_wrap_functional(t: *mut CTensor, level: i64) -> *mut CTensor;
    pub fn at_func_unwrap_functional(t: *mut CTensor, views: bool) -> *mut CTensor;
    pub fn at_func_propagate_mutation(original: *mut CTensor, wrapped: *mut CTensor, views: bool);
}
