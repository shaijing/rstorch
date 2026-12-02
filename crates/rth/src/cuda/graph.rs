use super::CudaStream;
use crate::{Result, RthError};
use rth_sys::cuda::runtime as ffi;
use std::{ffi::c_void, ptr::NonNull};

/// CUDA's restrictions on side effects during stream capture.
#[derive(Debug, Clone, Copy, Default)]
#[repr(i32)]
pub enum CudaCaptureMode {
    #[default]
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

/// An executable CUDA graph captured on a non-default stream.
pub struct CudaGraph {
    handle: NonNull<c_void>,
    captured: bool,
}

impl CudaGraph {
    /// Captures CUDA work issued by the closure using global capture mode.
    ///
    /// # Safety
    /// Follow the requirements of [Self::capture_with_mode].
    pub unsafe fn capture<T>(
        stream: &CudaStream,
        f: impl FnOnce() -> Result<T>,
    ) -> Result<(Self, T)> {
        unsafe { Self::capture_with_mode(stream, CudaCaptureMode::Global, f) }
    }

    /// Captures the callback and returns the graph and the callback's result.
    /// Warm up the operations on the capture stream before calling this.
    ///
    /// # Safety
    /// The callback must be safe for CUDA stream capture. The storage addresses
    /// of referenced external tensors and other resources must stay valid for
    /// all replays, including asynchronous work after replay returns. Ensure
    /// stream ordering between input writes, replay, output reads and graph
    /// destruction. Returned tensors are written by future replays.
    pub unsafe fn capture_with_mode<T>(
        stream: &CudaStream,
        mode: CudaCaptureMode,
        f: impl FnOnce() -> Result<T>,
    ) -> Result<(Self, T)> {
        stream.with_current(|| {
            let raw = unsafe_torch_err!(ffi::at_cuda_graph_new());
            let handle = NonNull::new(raw)
                .ok_or_else(|| RthError::Torch("CUDA graph allocation failed".into()))?;
            let mut graph = Self { handle, captured: false };
            unsafe_torch_err!(ffi::at_cuda_graph_capture_begin(handle.as_ptr(), mode as i32));
            let guard = CaptureGuard(Some(handle));
            let result = f();
            let end = guard.finish();
            let value = result?;
            end?;
            graph.captured = true;
            Ok((graph, value))
        })?
    }

    /// Enqueues the graph on the current stream for its capture device.
    ///
    /// # Safety
    /// The resources and stream ordering required by [Self::capture] must
    /// still be valid when this replay executes.
    pub unsafe fn replay(&mut self) -> Result<()> {
        if !self.captured {
            return Err(RthError::Torch("CUDA graph has been reset".into()));
        }
        unsafe_torch_err!(ffi::at_cuda_graph_replay(self.handle.as_ptr()));
        Ok(())
    }

    /// Releases graph resources. All work that uses this graph must be complete.
    ///
    /// # Safety
    /// Synchronize all replay streams before resetting.
    pub unsafe fn reset(&mut self) -> Result<()> {
        unsafe_torch_err!(ffi::at_cuda_graph_reset(self.handle.as_ptr()));
        self.captured = false;
        Ok(())
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe { ffi::at_cuda_graph_free(self.handle.as_ptr()) };
    }
}

struct CaptureGuard(Option<NonNull<c_void>>);

impl CaptureGuard {
    fn finish(mut self) -> Result<()> {
        let handle = self.0.take().unwrap();
        end_capture(handle)
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            let _ = end_capture(handle);
        }
    }
}

fn end_capture(handle: NonNull<c_void>) -> Result<()> {
    unsafe_torch_err!(ffi::at_cuda_graph_capture_end(handle.as_ptr()));
    Ok(())
}
