use crate::{Result, RthError, Tensor};

#[derive(Debug, Clone, Copy, Default)]
#[repr(i64)]
pub enum GridSampleMode {
    /// Uses bilinear interpolation in 2D and trilinear interpolation in 3D.
    #[default]
    Bilinear,
    Nearest,
    Bicubic,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(i64)]
pub enum GridSamplePadding {
    #[default]
    Zeros,
    Border,
    Reflection,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GridSampleOptions {
    pub mode: GridSampleMode,
    pub padding: GridSamplePadding,
    pub align_corners: bool,
}

/// Samples a 2D image or a 3D volume using normalized grid coordinates.
pub fn grid_sample(input: &Tensor, grid: &Tensor, options: GridSampleOptions) -> Result<Tensor> {
    input.f_grid_sampler(grid, options.mode as i64, options.padding as i64, options.align_corners)
}

/// Builds a normalized sampling grid for an NCHW or NCDHW output size.
pub fn affine_grid(theta: &Tensor, size: &[i64], align_corners: bool) -> Result<Tensor> {
    if !matches!(size.len(), 4 | 5) || size.iter().any(|&dim| dim <= 0) {
        return Err(RthError::Shape("affine_grid requires a positive NCHW or NCDHW size".into()));
    }
    let rank = (size.len() - 2) as i64;
    if theta.size() != [size[0], rank, rank + 1] || !theta.f_is_floating_point()? {
        return Err(RthError::Shape(format!(
            "affine_grid requires floating-point theta of shape [{}, {rank}, {}]",
            size[0],
            rank + 1,
        )));
    }
    Tensor::f_affine_grid_generator(theta, size, align_corners)
}

#[derive(Debug, Clone, Copy)]
pub struct FoldOptions {
    pub dilation: [i64; 2],
    pub padding: [i64; 2],
    pub stride: [i64; 2],
}

impl Default for FoldOptions {
    fn default() -> Self {
        Self { dilation: [1; 2], padding: [0; 2], stride: [1; 2] }
    }
}

pub fn unfold(input: &Tensor, kernel_size: [i64; 2], options: FoldOptions) -> Tensor {
    input.im2col(kernel_size, options.dilation, options.padding, options.stride)
}

/// Combines sliding blocks, summing contributions in overlapping regions.
pub fn fold(
    input: &Tensor,
    output_size: [i64; 2],
    kernel_size: [i64; 2],
    options: FoldOptions,
) -> Tensor {
    input.col2im(output_size, kernel_size, options.dilation, options.padding, options.stride)
}
