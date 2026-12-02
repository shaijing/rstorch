//! LibTorch backend and quantization settings.

use libc::c_int;

unsafe extern "C" {
    pub fn at_set_qengine(qengine: c_int);
    pub fn at_context_has_openmp() -> bool;
    pub fn at_context_has_mkl() -> bool;
    pub fn at_context_has_lapack() -> bool;
    pub fn at_context_has_mkldnn() -> bool;
    pub fn at_context_has_magma() -> bool;
    pub fn at_context_has_cuda() -> bool;
    pub fn at_context_has_cudart() -> bool;
    pub fn at_context_has_cusolver() -> bool;
    pub fn at_context_has_hip() -> bool;
    pub fn at_context_has_ipu() -> bool;
    pub fn at_context_has_xla() -> bool;
    pub fn at_context_has_lazy() -> bool;
    pub fn at_context_has_mps() -> bool;
    pub fn at_context_version_cudnn() -> i64;
    pub fn at_context_version_cudart() -> i64;
}
