//! Devices on which tensor computations are run.

use crate::cuda::Cuda;

/// A torch device.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Device {
    /// The main CPU device.
    Cpu,
    /// The main GPU device.
    Cuda(usize),
    /// The main MPS device.
    Mps,
    /// The main Vulkan device.
    Vulkan,
    /// Shape-only tensors without physical storage.
    Meta,
    /// An Intel XPU device.
    Xpu(usize),
    /// A Meta Training and Inference Accelerator.
    Mtia(usize),
}

impl Device {
    pub(super) fn c_int(self) -> libc::c_int {
        match self {
            Device::Cpu => -1,
            Device::Cuda(index) => encode_index(0, index),
            Device::Mps => -2,
            Device::Vulkan => -3,
            Device::Meta => -4,
            Device::Xpu(index) => encode_index(-0x1000, index),
            Device::Mtia(index) => encode_index(-0x2000, index),
        }
    }

    pub(super) fn from_c_int(v: libc::c_int) -> Self {
        match v {
            -1 => Device::Cpu,
            -2 => Device::Mps,
            -3 => Device::Vulkan,
            -4 => Device::Meta,
            -4096..=-3969 => Device::Xpu((v + 0x1000) as usize),
            -8192..=-8065 => Device::Mtia((v + 0x2000) as usize),
            index if index >= 0 => Device::Cuda(index as usize),
            _ => panic!("unexpected device {v}"),
        }
    }

    /// Returns a GPU device if available, else default to CPU.
    pub fn cuda_if_available() -> Device {
        if Cuda::is_available() {
            Device::Cuda(0)
        } else {
            Device::Cpu
        }
    }

    pub fn is_cuda(self) -> bool {
        matches!(self, Device::Cuda(_))
    }
}

fn encode_index(base: libc::c_int, index: usize) -> libc::c_int {
    i8::try_from(index).map_or(-5, |index| base + i32::from(index))
}
