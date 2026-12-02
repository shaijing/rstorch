//! Shape, padding, shuffle and sliding-window layers.

use super::Module;
use crate::Tensor;

#[derive(Debug, Clone, Copy)]
pub struct Flatten {
    pub start_dim: i64,
    pub end_dim: i64,
}

impl Default for Flatten {
    fn default() -> Self {
        Self { start_dim: 1, end_dim: -1 }
    }
}

impl Module for Flatten {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.flatten(self.start_dim, self.end_dim)
    }
}

#[derive(Debug, Clone)]
pub struct Unflatten {
    pub dim: i64,
    pub sizes: Vec<i64>,
}

impl Module for Unflatten {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.unflatten(self.dim, self.sizes.as_slice())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PixelShuffle(pub i64);

impl Module for PixelShuffle {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.pixel_shuffle(self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PixelUnshuffle(pub i64);

impl Module for PixelUnshuffle {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.pixel_unshuffle(self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ChannelShuffle(pub i64);

impl Module for ChannelShuffle {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.channel_shuffle(self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum PadMode {
    Constant(f64),
    Reflect,
    Replicate,
    Circular,
}

#[derive(Debug, Clone)]
pub struct Pad {
    /// Padding pairs in ATen order, starting from the last dimension.
    pub padding: Vec<i64>,
    pub mode: PadMode,
}

impl Module for Pad {
    fn forward(&self, xs: &Tensor) -> Tensor {
        super::super::functional::pad(xs, self.padding.as_slice(), self.mode)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Unfold {
    pub kernel_size: [i64; 2],
    pub dilation: [i64; 2],
    pub padding: [i64; 2],
    pub stride: [i64; 2],
}

impl Unfold {
    pub fn new(kernel_size: [i64; 2]) -> Self {
        Self { kernel_size, dilation: [1; 2], padding: [0; 2], stride: [1; 2] }
    }
}

impl Module for Unfold {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.im2col(self.kernel_size, self.dilation, self.padding, self.stride)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Fold {
    pub output_size: [i64; 2],
    pub window: Unfold,
}

impl Module for Fold {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.col2im(
            self.output_size,
            self.window.kernel_size,
            self.window.dilation,
            self.window.padding,
            self.window.stride,
        )
    }
}
