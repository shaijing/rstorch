//! c10d rendezvous stores and process groups for Gloo (CPU) and NCCL (CUDA).
//!
//! All ranks must enqueue matching collectives in the same order. Async
//! operations use private buffers and publish the results through [Work].
//! CUDA callers should make inputs ready on their current stream before enqueueing.
//! `SyncBatchNorm::with_collective(group.clone())` uses a differentiable sum.
//! Each training rank must participate in the same forward and backward passes.

mod group;
mod store;

pub use group::{ProcessGroup, ReduceOp, Work};
pub use store::{Store, TcpStoreOptions};

use crate::{Result, RthError};
use std::time::Duration;

fn millis(timeout: Duration) -> Result<i64> {
    i64::try_from(timeout.as_millis())
        .ok()
        .filter(|&ms| ms > 0)
        .ok_or_else(|| error("distributed timeout must be at least one millisecond and fit in i64"))
}

fn error(message: &str) -> RthError {
    RthError::Torch(message.into())
}
