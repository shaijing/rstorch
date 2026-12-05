//! Capture LibTorch operations and named regions as a Chrome trace.
//!
//! ```no_run
//! use rth::profiler::{Profiler, ProfilerActivity};
//! use rth::{Device, Kind, Tensor};
//!
//! # fn main() -> Result<(), rth::RthError> {
//! let profiler = Profiler::start(&[ProfilerActivity::Cpu])?;
//! {
//!     let _region = profiler.record_function("forward")?;
//!     let input = Tensor::ones([16, 16], (Kind::Float, Device::Cpu));
//!     let _output = input.matmul(&input);
//! }
//! profiler.stop()?.export_chrome_trace("trace.json")?;
//! # Ok(())
//! # }
//! ```

use crate::{RthError, utils::path_to_cstring};
use rth_sys::profiler as sys;
use std::ffi::{CString, c_void};
use std::fs;
use std::io;
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard, TryLockError};

static SESSION: Mutex<()> = Mutex::new(());

/// Activities captured by Kineto.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilerActivity {
    /// ATen operations and user regions on the CPU.
    Cpu,
    /// CUDA activity. Requires a CUDA device and Kineto CUDA support.
    Cuda,
}

/// An active Kineto session, bound to the thread that started it.
#[must_use = "dropping the profiler stops collection and discards the trace"]
pub struct Profiler {
    _session: MutexGuard<'static, ()>,
    active: bool,
    _thread: PhantomData<*mut ()>,
}

impl Profiler {
    /// Starts collection. A single session can be active at a time.
    pub fn start(activities: &[ProfilerActivity]) -> Result<Self, RthError> {
        let session = match SESSION.try_lock() {
            Ok(session) => session,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err(RthError::Torch("a Kineto profiling session is already active".into()));
            }
        };
        unsafe_torch_err!(
            sys::at_profiler_start(
                activities.contains(&ProfilerActivity::Cpu),
                activities.contains(&ProfilerActivity::Cuda),
            ),
            format!("start Kineto profiler with activities {activities:?}")
        );
        Ok(Self { _session: session, active: true, _thread: PhantomData })
    }

    /// Starts a named region. Keep the returned guard alive for the duration of the region.
    /// Include CPU activity to capture user regions in the trace.
    pub fn record_function(&self, name: &str) -> Result<RecordFunction<'_>, RthError> {
        let label = CString::new(name)
            .map_err(|err| RthError::from(err).context(format!("record Kineto region {name:?}")))?;
        let handle = unsafe_torch_err!(
            sys::at_profiler_record(label.as_ptr()),
            format!("record Kineto region {name:?}")
        );
        let handle = NonNull::new(handle)
            .ok_or_else(|| RthError::Torch("LibTorch returned no record function".into()))?;
        Ok(RecordFunction { handle, _profiler: PhantomData })
    }

    /// Stops collection and returns the trace for export.
    pub fn stop(mut self) -> Result<ProfilerTrace, RthError> {
        self.active = false;
        let handle = unsafe_torch_err!(sys::at_profiler_stop(), "stop Kineto profiler");
        let handle = NonNull::new(handle)
            .ok_or_else(|| RthError::Torch("LibTorch returned no profiler trace".into()))?;
        Ok(ProfilerTrace { handle, exported: false })
    }
}

impl Drop for Profiler {
    fn drop(&mut self) {
        if self.active {
            // Drop also runs during unwinding, so discard the trace and any stop error.
            unsafe {
                sys::at_profiler_trace_free(sys::at_profiler_stop());
            }
            let _ = rth_sys::take_last_error();
        }
    }
}

/// A user region that ends when the guard is dropped.
#[must_use = "the region ends when this guard is dropped"]
pub struct RecordFunction<'a> {
    handle: NonNull<c_void>,
    _profiler: PhantomData<&'a Profiler>,
}

impl Drop for RecordFunction<'_> {
    fn drop(&mut self) {
        unsafe { sys::at_profiler_record_end(self.handle.as_ptr()) };
    }
}

/// A completed Kineto trace.
pub struct ProfilerTrace {
    handle: NonNull<c_void>,
    exported: bool,
}

impl ProfilerTrace {
    /// Writes the trace as Chrome trace JSON. Calling the native writer consumes the trace.
    pub fn export_chrome_trace(&mut self, path: impl AsRef<Path>) -> Result<(), RthError> {
        let path = path.as_ref();
        self.write_chrome_trace(path)
            .map_err(|err| err.context(format!("export Kineto trace to {}", path.display())))
    }

    fn write_chrome_trace(&mut self, path: &Path) -> Result<(), RthError> {
        if self.exported {
            return Err(RthError::Torch("the Kineto trace has already been exported".into()));
        }
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if path.file_name().is_none() {
            return Err(io::Error::other("Chrome trace destination needs a filename").into());
        }
        // Kineto can report file-open errors only in its logs and still consume the trace.
        if let Ok(metadata) = fs::metadata(path) {
            if !metadata.is_file() {
                return Err(
                    io::Error::other("Chrome trace destination must be a regular file").into()
                );
            }
        }
        let staging =
            tempfile::Builder::new().suffix(".json").tempfile_in(parent)?.into_temp_path();
        let native_path = path_to_cstring(&staging)?;
        self.exported = true;
        unsafe_torch_err!(sys::at_profiler_export(self.handle.as_ptr(), native_path.as_ptr()));
        if fs::metadata(&staging)?.len() == 0 {
            return Err(io::Error::other("Kineto produced an empty Chrome trace").into());
        }
        staging.persist(path).map_err(|error| error.error)?;
        Ok(())
    }
}

impl Drop for ProfilerTrace {
    fn drop(&mut self) {
        unsafe { sys::at_profiler_trace_free(self.handle.as_ptr()) };
    }
}
