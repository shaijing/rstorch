use super::{error, millis, Store};
use crate::{
    autograd::{self, AutogradFunction, BackwardContext, ForwardContext},
    nn::SyncBatchNormCollective,
    Device, Result, Tensor,
};
use libc::c_void;
use rth_sys::distributed as ffi;
use std::{
    ffi::CString,
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Debug, Clone, Copy)]
#[repr(i32)]
pub enum ReduceOp {
    Sum,
    Product,
    Min,
    Max,
    Average,
}

/// A c10d group with one transport and one local device.
#[derive(Debug, Clone)]
pub struct ProcessGroup {
    inner: Arc<GroupHandle>,
    rank: i32,
    size: i32,
    device: Device,
    timeout_ms: i64,
}

#[derive(Debug)]
struct GroupHandle {
    raw: NonNull<c_void>,
    enqueue: Mutex<()>,
    closed: bool,
}

// Calls that enqueue work are serialized. The native handle is immutable
// after construction and its lifetime extends through all pending Work.
unsafe impl Send for GroupHandle {}
unsafe impl Sync for GroupHandle {}

impl GroupHandle {
    fn shutdown(&mut self) -> Result<()> {
        if !self.closed {
            self.closed = true;
            unsafe_torch_err!(ffi::at_dist_group_shutdown(self.raw.as_ptr()));
        }
        Ok(())
    }
}

impl Drop for GroupHandle {
    fn drop(&mut self) {
        let _ = self.shutdown();
        unsafe { ffi::at_dist_group_free(self.raw.as_ptr()) }
    }
}

impl ProcessGroup {
    pub fn gloo_is_available() -> bool {
        unsafe { ffi::at_dist_backend_available(0) }
    }
    pub fn nccl_is_available() -> bool {
        unsafe { ffi::at_dist_backend_available(1) }
    }

    /// Gloo process group for CPU tensors. The interface is optional.
    pub fn gloo(
        store: &Store,
        rank: i32,
        size: i32,
        interface: Option<&str>,
        timeout: Duration,
    ) -> Result<Self> {
        Self::new(store, rank, size, Device::Cpu, interface, timeout)
    }

    /// NCCL process group bound to a local CUDA device.
    pub fn nccl(
        store: &Store,
        rank: i32,
        size: i32,
        device: usize,
        timeout: Duration,
    ) -> Result<Self> {
        Self::new(store, rank, size, Device::Cuda(device), None, timeout)
    }

    fn new(
        store: &Store,
        rank: i32,
        size: i32,
        device: Device,
        interface: Option<&str>,
        timeout: Duration,
    ) -> Result<Self> {
        let (backend, index) = match device {
            Device::Cpu => (0, -1),
            Device::Cuda(device) => (1, crate::cuda::cuda_index(device)?),
            _ => unreachable!(),
        };
        let timeout_ms = millis(timeout)?;
        let interface = interface.map(CString::new).transpose()?;
        let raw = unsafe_torch_err!(ffi::at_dist_group_new(
            store.raw(),
            backend,
            rank,
            size,
            index,
            interface.as_ref().map_or(ptr::null(), |interface| interface.as_ptr()),
            timeout_ms,
        ));
        let raw = NonNull::new(raw).ok_or_else(|| error("c10d process group creation failed"))?;
        Ok(Self {
            inner: Arc::new(GroupHandle { raw, enqueue: Mutex::new(()), closed: false }),
            rank,
            size,
            device,
            timeout_ms,
        })
    }

    pub(super) fn same_group(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn rank(&self) -> i32 {
        self.rank
    }
    pub fn size(&self) -> i32 {
        self.size
    }
    pub fn device(&self) -> Device {
        self.device
    }

    /// Shuts down the transport once this is the only remaining group handle.
    /// Finish pending work and drop group clones on each rank before calling it.
    pub fn shutdown(&mut self) -> Result<()> {
        Arc::get_mut(&mut self.inner)
            .ok_or_else(|| error("process group still has clones or outstanding work"))?
            .shutdown()
    }

    pub fn all_reduce_async(&self, input: &Tensor, op: ReduceOp) -> Result<Work> {
        let data = self.copy_input(input)?;
        let (op, divisor) = self.reduction(op, &data)?;
        let handle = self.enqueue(|group| {
            Ok(unsafe_torch_err!(ffi::at_dist_allreduce(group, data.c_tensor, op)))
        })?;
        Work::new(self, handle, vec![data], Vec::new(), divisor)
    }

    pub fn all_reduce(&self, input: &Tensor, op: ReduceOp) -> Result<Tensor> {
        self.all_reduce_async(input, op)?.wait_one()
    }

    pub fn broadcast_async(&self, input: &Tensor, root: i32) -> Result<Work> {
        self.check_root(root)?;
        let data = self.copy_input(input)?;
        let handle = self.enqueue(|group| {
            Ok(unsafe_torch_err!(ffi::at_dist_broadcast(group, data.c_tensor, root)))
        })?;
        Work::new(self, handle, vec![data], Vec::new(), None)
    }

    pub fn broadcast(&self, input: &Tensor, root: i32) -> Result<Tensor> {
        self.broadcast_async(input, root)?.wait_one()
    }

    /// Only the root receives a tensor. Other ranks get an empty result vector.
    pub fn reduce_async(&self, input: &Tensor, op: ReduceOp, root: i32) -> Result<Work> {
        self.check_root(root)?;
        let data = self.copy_input(input)?;
        let (op, divisor) = self.reduction(op, &data)?;
        let handle = self.enqueue(|group| {
            Ok(unsafe_torch_err!(ffi::at_dist_reduce(group, data.c_tensor, op, root)))
        })?;
        let (outputs, buffers) =
            if self.rank == root { (vec![data], vec![]) } else { (vec![], vec![data]) };
        Work::new(self, handle, outputs, buffers, divisor)
    }

    pub fn reduce(&self, input: &Tensor, op: ReduceOp, root: i32) -> Result<Option<Tensor>> {
        Ok(self.reduce_async(input, op, root)?.wait()?.pop())
    }

    pub fn all_gather_async(&self, input: &Tensor) -> Result<Work> {
        let data = self.copy_input(input)?;
        let outputs = (0..self.size).map(|_| data.f_empty_like()).collect::<Result<Vec<_>>>()?;
        let pointers: Vec<_> = outputs.iter().map(|t| t.c_tensor).collect();
        let handle = self.enqueue(|group| {
            Ok(unsafe_torch_err!(ffi::at_dist_allgather(
                group,
                data.c_tensor,
                pointers.as_ptr(),
                pointers.len(),
            )))
        })?;
        Work::new(self, handle, outputs, vec![data], None)
    }

    pub fn all_gather(&self, input: &Tensor) -> Result<Vec<Tensor>> {
        self.all_gather_async(input)?.wait()
    }

    /// Reduces one equal-shaped chunk per destination rank and returns this
    /// rank's chunk. Gloo implements this using one all-reduce over the chunks.
    pub fn reduce_scatter_async(&self, chunks: &[Tensor], op: ReduceOp) -> Result<Work> {
        if chunks.len() != self.size as usize {
            return Err(error("reduce_scatter requires one chunk per rank"));
        }
        let first = &chunks[0];
        self.check_input(first)?;
        for chunk in chunks.iter().skip(1) {
            self.check_input(chunk)?;
            if chunk.size() != first.size() || chunk.kind() != first.kind() {
                return Err(error("reduce_scatter chunks must have the same shape and dtype"));
            }
        }
        let _guard = crate::no_grad_guard();
        let (op, divisor) = self.reduction(op, first)?;
        if self.device == Device::Cpu {
            let data = Tensor::f_stack(chunks, 0)?;
            let output = data.f_select(0, i64::from(self.rank))?;
            let handle = self.enqueue(|group| {
                Ok(unsafe_torch_err!(ffi::at_dist_allreduce(group, data.c_tensor, op)))
            })?;
            Work::new(self, handle, vec![output], vec![data], divisor)
        } else {
            let data = chunks.iter().map(|t| self.copy_input(t)).collect::<Result<Vec<_>>>()?;
            let output = data[0].f_empty_like()?;
            let pointers: Vec<_> = data.iter().map(|t| t.c_tensor).collect();
            let handle = self.enqueue(|group| {
                Ok(unsafe_torch_err!(ffi::at_dist_reduce_scatter(
                    group,
                    output.c_tensor,
                    pointers.as_ptr(),
                    pointers.len(),
                    op,
                )))
            })?;
            Work::new(self, handle, vec![output], data, divisor)
        }
    }

    pub fn reduce_scatter(&self, chunks: &[Tensor], op: ReduceOp) -> Result<Tensor> {
        self.reduce_scatter_async(chunks, op)?.wait_one()
    }

    pub fn barrier_async(&self) -> Result<Work> {
        let index = match self.device {
            Device::Cuda(index) => crate::cuda::cuda_index(index)?,
            _ => -1,
        };
        let handle =
            self.enqueue(|group| Ok(unsafe_torch_err!(ffi::at_dist_barrier(group, index))))?;
        Work::new(self, handle, Vec::new(), Vec::new(), None)
    }

    pub fn barrier(&self) -> Result<()> {
        self.barrier_async()?.wait().map(|_| ())
    }

    fn check_input(&self, input: &Tensor) -> Result<()> {
        if !input.defined()
            || input.device() != self.device
            || input.is_sparse()
            || input.is_mkldnn()
        {
            return Err(error(
                "collective input must be a dense tensor on the process group's device",
            ));
        }
        Ok(())
    }

    fn copy_input(&self, input: &Tensor) -> Result<Tensor> {
        self.check_input(input)?;
        let _guard = crate::no_grad_guard();
        input.f_contiguous()?.f_clone_with_memory_format(None)
    }

    fn check_root(&self, root: i32) -> Result<()> {
        if !(0..self.size).contains(&root) {
            return Err(error("collective root rank is out of range"));
        }
        Ok(())
    }

    fn reduction(&self, op: ReduceOp, input: &Tensor) -> Result<(i32, Option<f64>)> {
        if matches!(op, ReduceOp::Average) {
            if !input.f_is_floating_point()? {
                return Err(error("average reduction requires a floating-point tensor"));
            }
            return Ok((ReduceOp::Sum as i32, Some(f64::from(self.size))));
        }
        Ok((op as i32, None))
    }

    fn enqueue(&self, f: impl FnOnce(*mut c_void) -> Result<*mut c_void>) -> Result<*mut c_void> {
        if self.inner.closed {
            return Err(error("process group has been shut down"));
        }
        let _guard = self.inner.enqueue.lock().map_err(|_| error("process group lock poisoned"))?;
        f(self.inner.raw.as_ptr())
    }
}

/// In-flight collective. Outputs are available after [Self::wait].
/// Dropping unfinished work waits for cleanup. A timeout follows the backend's
/// failure policy and may leave the process group unusable.
pub struct Work {
    raw: NonNull<c_void>,
    group: ProcessGroup,
    outputs: Vec<Tensor>,
    _buffers: Vec<Tensor>,
    divisor: Option<f64>,
    waited: bool,
}

impl Work {
    fn new(
        group: &ProcessGroup,
        raw: *mut c_void,
        outputs: Vec<Tensor>,
        buffers: Vec<Tensor>,
        divisor: Option<f64>,
    ) -> Result<Self> {
        let raw = NonNull::new(raw).ok_or_else(|| error("c10d returned no work handle"))?;
        Ok(Self { raw, group: group.clone(), outputs, _buffers: buffers, divisor, waited: false })
    }

    pub fn is_completed(&self) -> Result<bool> {
        Ok(unsafe_torch_err!(ffi::at_dist_work_completed(self.raw.as_ptr())))
    }

    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.wait_native(millis(timeout)?)
    }

    pub fn wait(mut self) -> Result<Vec<Tensor>> {
        self.wait_native(self.group.timeout_ms)?;
        if let Some(divisor) = self.divisor {
            let _guard = crate::no_grad_guard();
            for output in &mut self.outputs {
                let _ = output.f_div_scalar_(divisor)?;
            }
        }
        Ok(std::mem::take(&mut self.outputs))
    }

    fn wait_native(&mut self, timeout_ms: i64) -> Result<()> {
        if !self.waited {
            let complete = unsafe_torch_err!(ffi::at_dist_work_wait(self.raw.as_ptr(), timeout_ms));
            if !complete {
                return Err(error("c10d work was aborted"));
            }
            self.waited = true;
        }
        Ok(())
    }

    fn wait_one(self) -> Result<Tensor> {
        self.wait()?.pop().ok_or_else(|| error("collective did not return a tensor"))
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = self.wait_native(self.group.timeout_ms);
        unsafe { ffi::at_dist_work_free(self.raw.as_ptr()) };
    }
}

struct DifferentiableSum(ProcessGroup);

impl AutogradFunction for DifferentiableSum {
    type State = ();

    fn forward(&self, _ctx: &mut ForwardContext, inputs: &[Tensor]) -> Result<(Vec<Tensor>, ())> {
        Ok((vec![self.0.all_reduce(&inputs[0], ReduceOp::Sum)?], ()))
    }

    fn backward(
        &self,
        _ctx: &BackwardContext<'_>,
        _state: &(),
        grads: &[Tensor],
    ) -> Result<Vec<Option<Tensor>>> {
        Ok(vec![Some(SyncBatchNormCollective::sum(&self.0, &grads[0])?)])
    }
}

impl SyncBatchNormCollective for ProcessGroup {
    fn sum(&self, input: &Tensor) -> Result<Tensor> {
        if input.requires_grad() {
            autograd::apply(DifferentiableSum(self.clone()), &[input])?
                .pop()
                .ok_or_else(|| error("differentiable all-reduce returned no output"))
        } else {
            self.all_reduce(input, ReduceOp::Sum)
        }
    }
}
