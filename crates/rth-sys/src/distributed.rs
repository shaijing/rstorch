//! Native c10d process group and rendezvous bindings.

use crate::CTensor;
use libc::{c_char, c_void};

unsafe extern "C" {
    pub fn at_dist_file_store(path: *const c_char, workers: i32, timeout: i64) -> *mut c_void;
    pub fn at_dist_hash_store(timeout: i64) -> *mut c_void;
    pub fn at_dist_tcp_store(
        host: *const c_char,
        port: u16,
        server: bool,
        workers: i32,
        wait_workers: bool,
        timeout: i64,
    ) -> *mut c_void;
    pub fn at_dist_tcp_port(handle: *mut c_void) -> u16;
    pub fn at_dist_prefix_store(prefix: *const c_char, store: *mut c_void) -> *mut c_void;
    pub fn at_dist_store_free(handle: *mut c_void);
    pub fn at_dist_store_set(
        handle: *mut c_void,
        key: *const c_char,
        value: *const u8,
        size: usize,
    );
    pub fn at_dist_store_get(handle: *mut c_void, key: *const c_char) -> *mut CTensor;
    pub fn at_dist_store_add(handle: *mut c_void, key: *const c_char, value: i64) -> i64;
    pub fn at_dist_store_delete(handle: *mut c_void, key: *const c_char) -> bool;
    pub fn at_dist_store_check(
        handle: *mut c_void,
        keys: *const *const c_char,
        count: usize,
    ) -> bool;
    pub fn at_dist_store_wait(
        handle: *mut c_void,
        keys: *const *const c_char,
        count: usize,
        timeout: i64,
    );
    pub fn at_dist_backend_available(backend: i32) -> bool;
    pub fn at_dist_group_new(
        store: *mut c_void,
        backend: i32,
        rank: i32,
        size: i32,
        device: i32,
        interface: *const c_char,
        timeout: i64,
    ) -> *mut c_void;
    pub fn at_dist_set_grad(parameter: *mut CTensor, gradient: *mut CTensor);
    pub fn at_dist_group_free(group: *mut c_void);
    pub fn at_dist_group_shutdown(group: *mut c_void);
    pub fn at_dist_allreduce(group: *mut c_void, data: *mut CTensor, op: i32) -> *mut c_void;
    pub fn at_dist_broadcast(group: *mut c_void, data: *mut CTensor, root: i32) -> *mut c_void;
    pub fn at_dist_reduce(
        group: *mut c_void,
        data: *mut CTensor,
        op: i32,
        root: i32,
    ) -> *mut c_void;
    pub fn at_dist_allgather(
        group: *mut c_void,
        input: *mut CTensor,
        outputs: *const *mut CTensor,
        count: usize,
    ) -> *mut c_void;
    pub fn at_dist_reduce_scatter(
        group: *mut c_void,
        output: *mut CTensor,
        inputs: *const *mut CTensor,
        count: usize,
        op: i32,
    ) -> *mut c_void;
    pub fn at_dist_barrier(group: *mut c_void, device: i32) -> *mut c_void;
    pub fn at_dist_work_completed(work: *mut c_void) -> bool;
    pub fn at_dist_work_wait(work: *mut c_void, timeout: i64) -> bool;
    pub fn at_dist_work_free(work: *mut c_void);
}
