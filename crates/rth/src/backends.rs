//! Process-wide LibTorch backend policies.
//!
//! Configure these settings before concurrent model execution.

use crate::{Result, RthError};
use rth_sys::backend_policy as ffi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeterministicAlgorithms {
    Disabled,
    Warn,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Determinism {
    pub algorithms: DeterministicAlgorithms,
    pub cudnn: bool,
    pub onednn: bool,
    pub fill_uninitialized_memory: bool,
}

pub fn determinism() -> Result<Determinism> {
    let flags = unsafe_torch_err!(ffi::at_backend_determinism());
    let algorithms = match flags & 3 {
        1 => DeterministicAlgorithms::Error,
        3 => DeterministicAlgorithms::Warn,
        _ => DeterministicAlgorithms::Disabled,
    };
    Ok(Determinism {
        algorithms,
        cudnn: flags & 4 != 0,
        onednn: flags & 8 != 0,
        fill_uninitialized_memory: flags & 16 != 0,
    })
}

pub fn set_determinism(config: Determinism) -> Result<()> {
    let mode = match config.algorithms {
        DeterministicAlgorithms::Disabled => 0,
        DeterministicAlgorithms::Error => 1,
        DeterministicAlgorithms::Warn => 3,
    };
    let flags = mode
        | (i32::from(config.cudnn) << 2)
        | (i32::from(config.onednn) << 3)
        | (i32::from(config.fill_uninitialized_memory) << 4);
    unsafe_torch_err!(ffi::at_backend_set_determinism(flags));
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Float32MatmulPrecision {
    Highest,
    High,
    Medium,
}

pub fn float32_matmul_precision() -> Result<Float32MatmulPrecision> {
    match unsafe_torch_err!(ffi::at_backend_float32_matmul_precision()) {
        0 => Ok(Float32MatmulPrecision::Highest),
        1 => Ok(Float32MatmulPrecision::High),
        2 => Ok(Float32MatmulPrecision::Medium),
        _ => Err(unknown_mode()),
    }
}

pub fn set_float32_matmul_precision(mode: Float32MatmulPrecision) -> Result<()> {
    unsafe_torch_err!(ffi::at_backend_set_float32_matmul_precision(mode as i32));
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Float32Backend {
    Generic,
    Cuda,
    OneDnn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Float32Operation {
    All,
    Convolution,
    Rnn,
    Matmul,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Float32Precision {
    Inherit,
    Ieee,
    Tf32,
    Bf16,
    BackendDefault,
}

pub fn float32_precision(
    backend: Float32Backend,
    operation: Float32Operation,
) -> Result<Float32Precision> {
    match unsafe_torch_err!(ffi::at_backend_float32_precision(backend as i32, operation as i32)) {
        0 => Ok(Float32Precision::Inherit),
        1 => Ok(Float32Precision::Ieee),
        2 => Ok(Float32Precision::Tf32),
        3 => Ok(Float32Precision::Bf16),
        4 => Ok(Float32Precision::BackendDefault),
        _ => Err(unknown_mode()),
    }
}

pub fn set_float32_precision(
    backend: Float32Backend,
    operation: Float32Operation,
    precision: Float32Precision,
) -> Result<()> {
    unsafe_torch_err!(ffi::at_backend_set_float32_precision(
        backend as i32,
        operation as i32,
        precision as i32
    ));
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuBlasReductionType {
    Fp16,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CuBlasReductionPrecision {
    ReducedPrecision,
    FullPrecisionWithSplitK,
    FullPrecisionWithoutSplitK,
}

pub fn cublas_reduction_precision(dtype: CuBlasReductionType) -> Result<CuBlasReductionPrecision> {
    match unsafe_torch_err!(ffi::at_backend_reduction_precision(dtype == CuBlasReductionType::Bf16))
    {
        0 => Ok(CuBlasReductionPrecision::ReducedPrecision),
        1 => Ok(CuBlasReductionPrecision::FullPrecisionWithSplitK),
        2 => Ok(CuBlasReductionPrecision::FullPrecisionWithoutSplitK),
        _ => Err(unknown_mode()),
    }
}

pub fn set_cublas_reduction_precision(
    dtype: CuBlasReductionType,
    mode: CuBlasReductionPrecision,
) -> Result<()> {
    unsafe_torch_err!(ffi::at_backend_set_reduction_precision(
        dtype == CuBlasReductionType::Bf16,
        mode as i32
    ));
    Ok(())
}

pub fn allow_reduced_precision_math_sdpa() -> Result<bool> {
    Ok(unsafe_torch_err!(ffi::at_backend_allow_reduced_precision_sdpa()))
}

pub fn set_allow_reduced_precision_math_sdpa(allow: bool) -> Result<()> {
    unsafe_torch_err!(ffi::at_backend_set_allow_reduced_precision_sdpa(allow));
    Ok(())
}

fn unknown_mode() -> RthError {
    RthError::Torch("LibTorch returned an unknown precision policy".into())
}
