//! Decoded Pillow modes whose samples cannot all be held in `DynamicImage`.

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, RgbImage, RgbaImage};
use rth::{Kind, Result, Tensor};

use super::type_conversion::{raw_chw, tensor_pixels};
use super::{invalid, to_pil_image, PilImageMode};

/// An indexed image with an RGBA palette. The tensor representation contains
/// the original one-channel indices, including entries with transparency.
#[derive(Debug, Clone)]
pub struct PaletteImage {
    indices: GrayImage,
    palette: Vec<[u8; 4]>,
}

impl PaletteImage {
    pub fn new(indices: GrayImage, palette: Vec<[u8; 4]>) -> Result<Self> {
        if indices.width() == 0 || indices.height() == 0 || !(1..=256).contains(&palette.len()) {
            return Err(invalid("indexed images require nonempty dimensions and 1–256 colors"));
        }
        if indices.pixels().any(|pixel| usize::from(pixel[0]) >= palette.len()) {
            return Err(invalid("pixel index is outside the image palette"));
        }
        Ok(Self { indices, palette })
    }

    pub fn indices(&self) -> &GrayImage {
        &self.indices
    }

    pub fn palette(&self) -> &[[u8; 4]] {
        &self.palette
    }

    /// Expands indices to RGBA while retaining palette transparency.
    pub fn to_rgba8(&self) -> RgbaImage {
        RgbaImage::from_fn(self.indices.width(), self.indices.height(), |x, y| {
            image::Rgba(self.palette[usize::from(self.indices.get_pixel(x, y)[0])])
        })
    }
}

/// An owned decoded image that preserves its Pillow sample mode.
///
/// The buffers in `Hsv` and `Cmyk` hold the named color components in order.
/// Their `image` buffer types provide storage only.
#[derive(Debug, Clone)]
pub enum PillowImage {
    Dynamic(DynamicImage),
    Palette(PaletteImage),
    Hsv(RgbImage),
    Cmyk(RgbaImage),
    I32(ImageBuffer<Luma<i32>, Vec<i32>>),
    F32(ImageBuffer<Luma<f32>, Vec<f32>>),
}

impl From<DynamicImage> for PillowImage {
    fn from(image: DynamicImage) -> Self {
        Self::Dynamic(image)
    }
}

impl PillowImage {
    /// Returns dimensions in width, height order.
    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Dynamic(image) => (image.width(), image.height()),
            Self::Palette(image) => image.indices.dimensions(),
            Self::Hsv(image) => image.dimensions(),
            Self::Cmyk(image) => image.dimensions(),
            Self::I32(image) => image.dimensions(),
            Self::F32(image) => image.dimensions(),
        }
    }
}

impl super::PillowSource for PillowImage {
    fn to_unscaled_chw(&self) -> Result<Tensor> {
        let (width, height) = self.dimensions();
        match self {
            Self::Dynamic(image) => image.to_unscaled_chw(),
            Self::Palette(image) => raw_chw(image.indices.as_raw(), width, height, 1),
            Self::Hsv(image) => raw_chw(image.as_raw(), width, height, 3),
            Self::Cmyk(image) => raw_chw(image.as_raw(), width, height, 4),
            Self::I32(image) => raw_chw(image.as_raw(), width, height, 1),
            Self::F32(image) => raw_chw(image.as_raw(), width, height, 1),
        }
    }

    fn is_unsigned_16bit(&self) -> bool {
        matches!(self, Self::Dynamic(image) if image.is_unsigned_16bit())
    }
}

/// Output mode for converting a tensor to a [PillowImage].
#[derive(Debug, Clone, Copy)]
pub enum PillowMode<'a> {
    Dynamic(PilImageMode),
    Palette(&'a [[u8; 4]]),
    Hsv,
    Cmyk,
    I32,
    F32,
}

/// Converts a single HW or CHW tensor, preserving the requested sample mode.
/// Palette tensors contain Uint8 indices. I32 and F32 require their exact
/// sample dtype. HSV and CMYK accept byte or normalized floating samples.
pub fn to_pillow_image(tensor: &Tensor, mode: PillowMode<'_>) -> Result<PillowImage> {
    match mode {
        PillowMode::Dynamic(mode) => Ok(to_pil_image(tensor, Some(mode))?.into()),
        PillowMode::Palette(palette) => {
            if tensor.f_kind()? != Kind::Uint8 {
                return Err(invalid("palette indices require Uint8 samples"));
            }
            let image = to_pil_image(tensor, Some(PilImageMode::L))?.into_luma8();
            Ok(PillowImage::Palette(PaletteImage::new(image, palette.to_vec())?))
        }
        PillowMode::Hsv => {
            Ok(PillowImage::Hsv(to_pil_image(tensor, Some(PilImageMode::Rgb))?.into_rgb8()))
        }
        PillowMode::Cmyk => {
            Ok(PillowImage::Cmyk(to_pil_image(tensor, Some(PilImageMode::Rgba))?.into_rgba8()))
        }
        PillowMode::I32 | PillowMode::F32 => {
            let (channels, width, height, pixels) = tensor_pixels(tensor)?;
            if channels != 1 {
                return Err(invalid("I32 and F32 modes require a single channel"));
            }
            match (mode, tensor.f_kind()?) {
                (PillowMode::I32, Kind::Int) => {
                    ImageBuffer::from_raw(width, height, Vec::<i32>::try_from(pixels)?)
                        .map(PillowImage::I32)
                        .ok_or_else(|| invalid("invalid I32 image storage"))
                }
                (PillowMode::F32, Kind::Float) => {
                    ImageBuffer::from_raw(width, height, Vec::<f32>::try_from(pixels)?)
                        .map(PillowImage::F32)
                        .ok_or_else(|| invalid("invalid F32 image storage"))
                }
                _ => Err(invalid("I32 mode requires Int32 and F32 mode requires Float32")),
            }
        }
    }
}
