#[macro_use]
extern crate lazy_static;

#[macro_use]
pub mod utils;

pub mod accelerator;
pub mod amp;
pub mod autograd;
pub mod backends;
pub mod checkpoint;
pub mod cuda;
mod device;
pub mod distributed;
pub mod distributions;
mod error;
pub mod fft;
pub mod func;
#[cfg(feature = "image")]
mod image_conversion;
pub mod interop;
pub mod jit;
pub mod kind;
mod layout;
pub mod linalg;
pub mod masked;
mod memory_format;
pub mod nested;
pub mod nn;
pub mod optim;
#[cfg(feature = "python-extension")]
pub mod python;
pub mod quantization;
pub mod random;
mod scalar;
mod serialization;
pub mod signal;
pub mod sparse;
pub mod special;
mod storage;
mod tensor;

pub use accelerator::{Accelerator, AcceleratorStream};
pub use amp::autocast;
pub use autograd::{no_grad, no_grad_guard, with_grad, NoGradGuard};
pub use cuda::{Cuda, CudaEvent, CudaStream};
pub use device::Device;
pub use error::RthError;
pub use jit::{CModule, IValue, TrainableCModule};
pub use kind::{Kind, QScheme};
pub use layout::Layout;
pub use memory_format::MemoryFormat;
pub use random::Generator;
pub use scalar::Scalar;
pub use storage::Storage;
pub use tensor::{display, index, IndexOp, NewAxis, Reduction, Shape, Tensor, TensorIndexer};
pub use utils::data;
pub use utils::{
    get_num_interop_threads, get_num_threads, manual_seed, set_num_interop_threads,
    set_num_threads, QEngine,
};

pub type Result<T> = std::result::Result<T, RthError>;
