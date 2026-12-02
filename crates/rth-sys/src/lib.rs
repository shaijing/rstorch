//! Low-level Rust bindings for LibTorch.
//!
//! Handwritten bindings are grouped by PyTorch frontend domain. The crate
//! root re-exports the original bindings for compatibility. The generated
//! ATen operators are available through [tensor::generated].

pub mod accelerator;
pub mod amp;
pub mod autograd;
pub mod backend_policy;
pub mod backends;
pub mod cuda;
pub mod device;
pub mod distributed;
mod error;
pub mod func;
pub mod interop;
pub mod jit;
pub mod nn;
pub mod parallel;
#[cfg(feature = "python-extension")]
pub mod python;
pub mod random;
pub mod scalar;
pub mod serialization;
pub mod storage;
pub mod tensor;
mod traits;
pub mod vision;

pub use amp::{autocast::*, grad_scaling::*};
pub use autograd::*;
pub use backends::*;
pub use cuda::{events::*, streams::*};
pub use device::*;
pub use error::{get_and_reset_last_err, take_last_error, take_string};
pub use jit::{graph_executor::*, ivalue::*, module::*, tracing::*};
pub use nn::loss::*;
pub use parallel::*;
pub use random::*;
pub use scalar::*;
pub use serialization::{archive::*, stream as io};
pub use storage::*;
pub use tensor::{core::*, generated as c_generated};
pub use traits::{DoubleList, IntList, IntListOption};
pub use vision::*;
