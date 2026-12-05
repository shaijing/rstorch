//! Utility functions to manipulate images.
mod codecs;
mod heif;
mod orientation;
mod pillow;

pub use codecs::*;
pub use pillow::{decode_pillow_image, read_pillow_image};

use std::io;
use std::path::Path;

use rth::{Device, Kind, RthError, Tensor};

use crate::error::{external_error, with_path};
use crate::transforms::functional::{InterpolationMode, Size, pil, pil_to_tensor};

fn codec_error(error: ::image::ImageError) -> RthError {
    match error {
        ::image::ImageError::IoError(error) => error.into(),
        error => external_error("image codec error", error),
    }
}

pub(crate) fn decode(path: &Path) -> rth::Result<::image::DynamicImage> {
    let bytes = std::fs::read(path)?;
    if heif::format(&bytes).is_some() {
        return heif::decode(&bytes);
    }
    let mut reader = ::image::ImageReader::new(std::io::Cursor::new(bytes));
    if let Ok(format) = ::image::ImageFormat::from_path(path) {
        reader.set_format(format);
    }
    reader.with_guessed_format()?.decode().map_err(codec_error)
}

fn decoded_rgb(img: ::image::DynamicImage) -> rth::Result<Tensor> {
    pil_to_tensor(&::image::DynamicImage::ImageRgb8(img.into_rgb8()))
}

fn as_image(t: &Tensor) -> rth::Result<::image::DynamicImage> {
    let [channels, height, width] = t.size()[..] else {
        return Err(RthError::Shape("expected a CHW image tensor".into()));
    };
    let dimension = |n| {
        u32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| RthError::Shape("image dimensions must be positive and fit u32".into()))
    };
    let (width, height) = (dimension(width)?, dimension(height)?);
    if !(1..=4).contains(&channels) {
        return Err(RthError::Shape("expected one to four image channels".into()));
    }
    let pixels =
        t.f_to_device(Device::Cpu)?.f_to_kind(Kind::Uint8)?.f_permute([1, 2, 0])?.f_contiguous()?;
    let mut bytes = vec![0; pixels.numel()];
    let len = bytes.len();
    pixels.f_copy_data_u8(&mut bytes, len)?;
    pil::from_raw(width, height, channels as usize, bytes)
}

/// Loads an image from a file as a CHW RGB byte tensor.
pub fn load<T: AsRef<Path>>(path: T) -> rth::Result<Tensor> {
    let path = path.as_ref();
    with_path("load image from", path, || decoded_rgb(decode(path)?))
}

/// Loads an image from memory as a CHW RGB byte tensor.
pub fn load_from_memory(img_data: &[u8]) -> rth::Result<Tensor> {
    decoded_rgb(codecs::decode_dynamic(img_data)?)
}

/// Saves a CHW image or a singleton NCHW batch as an 8-bit image.
pub fn save<T: AsRef<Path>>(t: &Tensor, path: T) -> rth::Result<()> {
    let path = path.as_ref();
    with_path("save image to", path, || save_image(t, path))
}

fn save_image(t: &Tensor, path: &Path) -> rth::Result<()> {
    let tensor = if matches!(t.size().as_slice(), [1, _, _, _]) {
        t.f_squeeze_dim(0)?
    } else {
        t.shallow_clone()
    };
    let image = as_image(&tensor)?;
    let extension = path.extension().and_then(|ext| ext.to_str());
    match extension.map(str::to_ascii_lowercase).as_deref() {
        Some("jpg" | "jpeg") => {
            let file = std::fs::File::create(path)?;
            ::image::codecs::jpeg::JpegEncoder::new_with_quality(file, 90)
                .encode_image(&image.into_rgb8())
                .map_err(codec_error)
        }
        Some("bmp") => image.save_with_format(path, ::image::ImageFormat::Bmp).map_err(codec_error),
        Some("tga") => image.save_with_format(path, ::image::ImageFormat::Tga).map_err(codec_error),
        _ => image.save_with_format(path, ::image::ImageFormat::Png).map_err(codec_error),
    }
}

/// Resizes a CHW image as an 8-bit CPU tensor using Pillow-style bilinear interpolation.
pub fn resize(t: &Tensor, out_w: i64, out_h: i64) -> rth::Result<Tensor> {
    pil_to_tensor(&pil::resize(
        &as_image(t)?,
        Size::exact(out_h, out_w),
        InterpolationMode::Bilinear,
    )?)
}

/// Resizes an HWC image and returns a center-cropped CHW image.
pub fn resize_preserve_aspect_ratio_hwc(t: &Tensor, out_w: i64, out_h: i64) -> rth::Result<Tensor> {
    resize_preserve_aspect_ratio(&t.f_permute([2, 0, 1])?, out_w, out_h)
}

fn cover(img: &::image::DynamicImage, width: i64, height: i64) -> rth::Result<Tensor> {
    if width <= 0 || height <= 0 || img.width() == 0 || img.height() == 0 {
        return Err(RthError::Shape("image and output dimensions must be positive".into()));
    }
    let w = i128::from(img.width());
    let h = i128::from(img.height());
    let resize_w = i64::try_from(i128::from(height) * w / h).unwrap_or(i64::MAX).max(width);
    let resize_h = i64::try_from(i128::from(width) * h / w).unwrap_or(i64::MAX).max(height);
    let img = pil::resize(img, Size::exact(resize_h, resize_w), InterpolationMode::Bilinear)?;
    pil_to_tensor(&pil::crop(&img, (resize_h - height) / 2, (resize_w - width) / 2, height, width)?)
}

/// Resizes a CHW image, preserving the aspect ratio by taking a center crop.
pub fn resize_preserve_aspect_ratio(t: &Tensor, out_w: i64, out_h: i64) -> rth::Result<Tensor> {
    cover(&as_image(t)?, out_w, out_h)
}

/// Loads an RGB image, resizes it and takes a center crop.
pub fn load_and_resize<T: AsRef<Path>>(path: T, out_w: i64, out_h: i64) -> rth::Result<Tensor> {
    let path = path.as_ref();
    with_path("load and resize image from", path, || {
        let img = ::image::DynamicImage::ImageRgb8(decode(path)?.into_rgb8());
        cover(&img, out_w, out_h)
    })
}

/// Decodes an RGB image from memory, resizes it and takes a center crop.
pub fn load_and_resize_from_memory(img_data: &[u8], out_w: i64, out_h: i64) -> rth::Result<Tensor> {
    let img = codecs::decode_dynamic(img_data)?;
    cover(&::image::DynamicImage::ImageRgb8(img.into_rgb8()), out_w, out_h)
}

fn visit_dirs(dir: &Path, files: &mut Vec<std::fs::DirEntry>) -> Result<(), RthError> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            let path = entry.path();
            with_path("scan image directory", &path, || visit_dirs(&path, files))?;
        } else if entry
            .file_name()
            .to_str()
            .is_some_and(|s| s.ends_with(".png") || s.ends_with(".jpg"))
        {
            files.push(entry);
        }
    }
    Ok(())
}

/// Loads decodable images in a directory and its real subdirectories.
/// Individual image errors are skipped if at least one image loads successfully.
pub fn load_dir<T: AsRef<Path>>(path: T, out_w: i64, out_h: i64) -> Result<Tensor, RthError> {
    let mut files: Vec<std::fs::DirEntry> = vec![];
    let path = path.as_ref();
    with_path("scan image directory", path, || visit_dirs(path, &mut files))?;
    if files.is_empty() {
        return Err(RthError::Io(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no image found in {path:?}"),
        )));
    }
    let mut images = Vec::new();
    let mut first_error = None;
    for file in files {
        match load_and_resize(file.path(), out_w, out_h) {
            Ok(image) => images.push(image),
            Err(err) => {
                first_error.get_or_insert(err);
            }
        }
    }
    if let Some(err) = first_error.filter(|_| images.is_empty()) {
        return Err(err.context(format!("no image could be loaded from {}", path.display())));
    }
    with_path("stack images from", path, || Tensor::f_stack(&images, 0))
}
