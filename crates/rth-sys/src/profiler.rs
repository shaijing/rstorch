use libc::{c_char, c_void};

unsafe extern "C" {
    pub fn at_profiler_start(cpu: bool, cuda: bool);
    pub fn at_profiler_stop() -> *mut c_void;
    pub fn at_profiler_export(trace: *mut c_void, path: *const c_char);
    pub fn at_profiler_trace_free(trace: *mut c_void);
    pub fn at_profiler_record(name: *const c_char) -> *mut c_void;
    pub fn at_profiler_record_end(region: *mut c_void);
}
