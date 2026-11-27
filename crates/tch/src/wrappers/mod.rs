#[macro_use]
pub mod utils;

pub use utils::{
    get_num_interop_threads, get_num_threads, manual_seed, set_num_interop_threads,
    set_num_threads, QEngine,
};

pub(crate) mod device;
pub(crate) mod execution;
pub(crate) mod image;
pub mod jit;
pub mod kind;
pub(crate) mod layout;
pub(crate) mod memory_format;
pub(crate) mod optimizer;
#[cfg(feature = "python-extension")]
pub mod python;
pub(crate) mod scalar;
pub(crate) mod storage;
pub(crate) mod stream;
pub(crate) mod tensor;
#[allow(clippy::all)]
pub(crate) mod tensor_fallible_generated {
    include!(concat!(env!("OUT_DIR"), "/tensor_fallible_generated.rs"));
}
#[allow(clippy::all)]
pub(crate) mod tensor_generated {
    include!(concat!(env!("OUT_DIR"), "/tensor_generated.rs"));
}
