use std::{
    io::{Seek, Write},
    path::Path,
};

use image::ImageOutputFormat;
use rth::{Kind, Result, Tensor};

use crate::transforms::functional::{to_pil_image, PilImageMode};

use super::invalid;

/// A tensor in HW, CHW or NCHW layout, or a list of equal-size CHW images.
pub enum GridInput<'a> {
    Tensor(&'a Tensor),
    Images(&'a [Tensor]),
}

impl<'a> From<&'a Tensor> for GridInput<'a> {
    fn from(input: &'a Tensor) -> Self {
        Self::Tensor(input)
    }
}

impl<'a> From<&'a [Tensor]> for GridInput<'a> {
    fn from(input: &'a [Tensor]) -> Self {
        Self::Images(input)
    }
}

impl<'a> From<&'a Vec<Tensor>> for GridInput<'a> {
    fn from(input: &'a Vec<Tensor>) -> Self {
        Self::Images(input)
    }
}

impl<'a, const N: usize> From<&'a [Tensor; N]> for GridInput<'a> {
    fn from(input: &'a [Tensor; N]) -> Self {
        Self::Images(input)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GridOptions {
    /// Maximum number of images per row.
    pub nrow: i64,
    pub padding: i64,
    pub normalize: bool,
    pub value_range: Option<[f64; 2]>,
    pub scale_each: bool,
    pub pad_value: f64,
}

impl Default for GridOptions {
    fn default() -> Self {
        Self {
            nrow: 8,
            padding: 2,
            normalize: false,
            value_range: None,
            scale_each: false,
            pad_value: 0.0,
        }
    }
}

/// Tiles a batch into one CHW tensor, retaining the device and data type.
/// Grayscale images become RGB. A one-image batch has no tile padding.
pub fn make_grid<'a>(input: impl Into<GridInput<'a>>, options: GridOptions) -> Result<Tensor> {
    if options.nrow <= 0 || options.padding < 0 {
        return Err(invalid("grid nrow must be positive and padding must be nonnegative"));
    }
    let input = match input.into() {
        GridInput::Tensor(image) => match image.dim() {
            2 => image.f_unsqueeze(0)?.f_unsqueeze(0)?,
            3 => image.f_unsqueeze(0)?,
            4 => image.shallow_clone(),
            _ => return Err(invalid("expected an HW, CHW or NCHW tensor")),
        },
        GridInput::Images(images) => {
            if images.is_empty() || images.iter().any(|image| image.dim() != 3) {
                return Err(invalid("expected a nonempty list of CHW images"));
            }
            Tensor::f_stack(images, 0)?
        }
    };
    let (batch, channels, h, w) = input.size4()?;
    if batch <= 0 || channels <= 0 || h <= 0 || w <= 0 {
        return Err(invalid("grid image dimensions and batch must be positive"));
    }
    let (input, channels) = if channels == 1 {
        (input.f_expand([batch, 3, h, w], false)?, 3)
    } else {
        (input, channels)
    };
    let input = if options.normalize {
        if !input.f_is_floating_point()? {
            return Err(invalid("grid normalization requires floating-point images"));
        }
        if let Some([low, high]) = options.value_range {
            if !low.is_finite() || !high.is_finite() || low > high {
                return Err(invalid("grid normalization range must be finite and increasing"));
            }
            input.f_clamp(low, high)?.f_sub_scalar(low)?.f_div_scalar((high - low).max(1e-5))?
        } else {
            let dimensions: &[i64] = if options.scale_each { &[1, 2, 3] } else { &[0, 1, 2, 3] };
            let low = input.f_amin(dimensions, true)?;
            let high = input.f_amax(dimensions, true)?;
            input.f_sub(&low)?.f_div(&high.f_sub(&low)?.f_clamp_min(1e-5)?)?
        }
    } else {
        input
    };
    if batch == 1 {
        return input.f_squeeze_dim(0);
    }

    let columns = batch.min(options.nrow);
    let rows = (batch - 1) / columns + 1;
    let padding = options.padding;
    let tile_h = h.checked_add(padding).ok_or_else(|| invalid("grid tile height overflow"))?;
    let tile_w = w.checked_add(padding).ok_or_else(|| invalid("grid tile width overflow"))?;
    let grid_h = rows
        .checked_mul(tile_h)
        .filter(|n| n.checked_add(padding).is_some())
        .ok_or_else(|| invalid("grid height overflow"))?;
    let grid_w = columns
        .checked_mul(tile_w)
        .filter(|n| n.checked_add(padding).is_some())
        .ok_or_else(|| invalid("grid width overflow"))?;
    let empty =
        rows.checked_mul(columns).ok_or_else(|| invalid("grid tile count overflow"))? - batch;
    let tiles = input.f_pad([0, padding, 0, padding], "constant", options.pad_value)?;
    let tiles = if empty == 0 {
        tiles
    } else {
        let blanks = Tensor::f_full(
            [empty, channels, tile_h, tile_w],
            options.pad_value,
            (tiles.f_kind()?, tiles.device()),
        )?;
        Tensor::f_cat(&[tiles, blanks], 0)?
    };
    let grid = tiles
        .f_reshape([rows, columns, channels, tile_h, tile_w])?
        .f_permute([2, 0, 3, 1, 4])?
        .f_reshape([channels, grid_h, grid_w])?;
    grid.f_pad([padding, 0, padding, 0], "constant", options.pad_value)
}

/// Saves one image or a grid of images. Floating images are in `[0, 1]`;
/// uint8 images keep their byte values.
pub fn save_image<'a>(
    input: impl Into<GridInput<'a>>,
    path: impl AsRef<Path>,
    options: GridOptions,
) -> Result<()> {
    crate::io::image::save(&grid_bytes(input, options)?, path)
}

/// Writes an image or grid to a file-like destination in an explicit format.
pub fn write_image<'a, W: Write + Seek>(
    input: impl Into<GridInput<'a>>,
    writer: &mut W,
    format: ImageOutputFormat,
    options: GridOptions,
) -> Result<()> {
    let grid = grid_bytes(input, options)?;
    let mode = match grid.size()[0] {
        2 => Some(PilImageMode::La),
        3 => Some(PilImageMode::Rgb),
        4 => Some(PilImageMode::Rgba),
        _ => return Err(invalid("grid encoding requires two, three or four channels")),
    };
    to_pil_image(&grid, mode)?
        .write_to(writer, format)
        .map_err(|error| rth::RthError::FileFormat(error.to_string()))
}

fn grid_bytes<'a>(input: impl Into<GridInput<'a>>, options: GridOptions) -> Result<Tensor> {
    let _guard = rth::no_grad_guard();
    let grid = make_grid(input, options)?;
    if grid.f_kind()? == Kind::Uint8 {
        Ok(grid)
    } else if grid.f_is_floating_point()? {
        grid.f_mul_scalar(255.0)?.f_add_scalar(0.5)?.f_clamp(0.0, 255.0)?.f_to_kind(Kind::Uint8)
    } else {
        Err(invalid("image grids are encoded from uint8 or floating-point tensors"))
    }
}
