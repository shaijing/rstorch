//! Tensor-based image codec APIs.

use std::{fs, io::Cursor, path::Path, time::Duration};

use ::image::{
    AnimationDecoder, DynamicImage, GrayAlphaImage, GrayImage, ImageBuffer, ImageFormat,
};
use rth::{Device, Kind, Result, RthError, Tensor};

use super::{as_image, codec_error, heif, orientation};
use crate::error::{external_error, with_path};
use crate::transforms::functional::pil_to_tensor;

/// Channel layout requested from the decoder. Bit depth is independent of mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageReadMode {
    #[default]
    Unchanged,
    Gray,
    GrayAlpha,
    Rgb,
    RgbAlpha,
}

impl ImageReadMode {
    /// Alias for the RGBA channel layout.
    #[allow(non_upper_case_globals)]
    pub const Rgba: Self = Self::RgbAlpha;
}

/// Reads a file as a one-dimensional CPU byte tensor.
pub fn read_file(path: impl AsRef<Path>) -> Result<Tensor> {
    let path = path.as_ref();
    with_path("read bytes from", path, || Tensor::f_from_slice(&fs::read(path)?))
}

/// Writes a one-dimensional CPU byte tensor to a file.
pub fn write_file(path: impl AsRef<Path>, bytes: &Tensor) -> Result<()> {
    let path = path.as_ref();
    with_path("write bytes to", path, || {
        fs::write(path, cpu_bytes(bytes)?)?;
        Ok(())
    })
}

/// Reads and decodes an image, preserving unsigned 16-bit samples as Int32.
/// Animated GIFs with multiple frames are returned as TCHW.
pub fn read_image(
    path: impl AsRef<Path>,
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    let path = path.as_ref();
    with_path("read image from", path, || {
        decode_image_bytes(&fs::read(path)?, mode, apply_exif_orientation)
    })
}

/// Decodes a one-dimensional CPU byte tensor. Images are CHW (animated GIFs
/// with multiple images are TCHW). Unsigned 16-bit samples are represented
/// losslessly as Int32 tensors with values in 0–65535. The EXIF flag applies
/// to JPEG, PNG and WebP. HEIF container transforms are applied during decode.
pub fn decode_image(
    input: &Tensor,
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    decode_image_bytes(&cpu_bytes(input)?, mode, apply_exif_orientation)
}

/// Byte-slice version of [decode_image].
pub fn decode_image_bytes(
    bytes: &[u8],
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    if heif::format(bytes).is_some() {
        return convert(heif::decode(bytes)?, mode, None);
    }
    let format = ::image::guess_format(bytes).map_err(codec_error)?;
    if format == ImageFormat::Gif {
        let mode = if mode == ImageReadMode::Unchanged { ImageReadMode::Rgb } else { mode };
        return squeeze_frame_stack(gif_animation(bytes, mode)?.frames);
    }
    decode_raster(bytes, format, mode, apply_exif_orientation)
}

/// Decodes a PNG in CHW layout, including unsigned 16-bit samples as Int32.
pub fn decode_png(
    input: &Tensor,
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    decode_raster(&cpu_bytes(input)?, ImageFormat::Png, mode, apply_exif_orientation)
}

/// Decodes a JPEG in CHW layout on CPU. Set `apply_exif_orientation` to
/// honor the orientation in its EXIF APP1 segment.
pub fn decode_jpeg(
    input: &Tensor,
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    decode_raster(&cpu_bytes(input)?, ImageFormat::Jpeg, mode, apply_exif_orientation)
}

/// Decodes a nonempty batch of JPEG byte tensors on CPU.
pub fn decode_jpeg_batch(
    inputs: &[Tensor],
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Vec<Tensor>> {
    check_batch(inputs)?;
    inputs.iter().map(|input| decode_jpeg(input, mode, apply_exif_orientation)).collect()
}

/// Decodes JPEG bytes and returns pixels on the requested CPU or CUDA device.
/// CUDA decoding requires `cuda-jpeg` and an available nvJPEG runtime.
/// EXIF orientation is applied by the CPU decoder.
pub fn decode_jpeg_on_device(
    input: &Tensor,
    mode: ImageReadMode,
    device: Device,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    match device {
        Device::Cpu => decode_jpeg(input, mode, apply_exif_orientation),
        #[cfg(feature = "cuda-jpeg")]
        Device::Cuda(index) if !apply_exif_orientation => {
            super::super::cuda_jpeg::decode_jpeg(input, mode, index)
        }
        _ => Err(invalid("JPEG decode device or EXIF orientation is unsupported")),
    }
}

/// Batched version of [decode_jpeg_on_device], using nvJPEG's batch decoder
/// for CUDA targets when the feature and runtime are available.
pub fn decode_jpeg_batch_on_device(
    inputs: &[Tensor],
    mode: ImageReadMode,
    device: Device,
    apply_exif_orientation: bool,
) -> Result<Vec<Tensor>> {
    match device {
        Device::Cpu => decode_jpeg_batch(inputs, mode, apply_exif_orientation),
        #[cfg(feature = "cuda-jpeg")]
        Device::Cuda(index) if !apply_exif_orientation => {
            super::super::cuda_jpeg::decode_jpeg_batch(inputs, mode, index)
        }
        _ => Err(invalid("JPEG decode device or EXIF orientation is unsupported")),
    }
}

/// Decodes the first image from a WebP file.
pub fn decode_webp(input: &Tensor, mode: ImageReadMode) -> Result<Tensor> {
    decode_raster(&cpu_bytes(input)?, ImageFormat::WebP, mode, false)
}

fn decode_heif(input: &Tensor, mode: ImageReadMode, expected: heif::Format) -> Result<Tensor> {
    let input = cpu_bytes(input)?;
    if heif::format(&input) != Some(expected) {
        return Err(RthError::FileFormat("input is not the requested AVIF/HEIC format".into()));
    }
    convert(heif::decode(&input)?, mode, None)
}

/// Decodes the primary AVIF image, widening 10- and 12-bit samples to Int32 in 0–65535.
pub fn decode_avif(input: &Tensor, mode: ImageReadMode) -> Result<Tensor> {
    decode_heif(input, mode, heif::Format::Avif)
}

/// Decodes the primary HEIC image using the Rust heifer decoder.
pub fn decode_heic(input: &Tensor, mode: ImageReadMode) -> Result<Tensor> {
    decode_heif(input, mode, heif::Format::Heic)
}

/// A GIF's composited frames in TCHW layout and their display durations.
#[derive(Debug)]
pub struct GifAnimation {
    pub frames: Tensor,
    pub durations: Vec<Duration>,
}

/// Decodes all GIF frames as an RGB tensor. A single frame is returned as CHW.
pub fn decode_gif(input: &Tensor) -> Result<Tensor> {
    squeeze_frame_stack(gif_animation(&cpu_bytes(input)?, ImageReadMode::Rgb)?.frames)
}

/// Decodes GIF frames with display durations. `Unchanged` preserves alpha.
pub fn decode_gif_animation(input: &Tensor, mode: ImageReadMode) -> Result<GifAnimation> {
    gif_animation(&cpu_bytes(input)?, mode)
}

fn gif_animation(bytes: &[u8], mode: ImageReadMode) -> Result<GifAnimation> {
    let decoder = ::image::codecs::gif::GifDecoder::new(Cursor::new(bytes)).map_err(codec_error)?;
    let mut frames = Vec::new();
    let mut durations = Vec::new();
    for frame in decoder.into_frames() {
        let frame = frame.map_err(codec_error)?;
        let (numerator, denominator) = frame.delay().numer_denom_ms();
        durations
            .push(Duration::from_nanos(u64::from(numerator) * 1_000_000 / u64::from(denominator)));
        frames.push(convert(DynamicImage::ImageRgba8(frame.into_buffer()), mode, None)?);
    }
    if frames.is_empty() {
        return Err(RthError::FileFormat("GIF contains no frames".into()));
    }
    Ok(GifAnimation { frames: Tensor::f_stack(&frames, 0)?, durations })
}

fn squeeze_frame_stack(frames: Tensor) -> Result<Tensor> {
    if frames.size()[0] == 1 {
        frames.f_squeeze_dim(0)
    } else {
        Ok(frames)
    }
}

/// Encodes a CHW byte tensor with one or three channels as JPEG bytes.
/// Quality ranges from 1 to 100.
pub fn encode_jpeg(input: &Tensor, quality: i64) -> Result<Tensor> {
    #[cfg(feature = "cuda-jpeg")]
    if input.device().is_cuda() {
        return super::super::cuda_jpeg::encode_jpeg(input, quality);
    }
    if !(1..=100).contains(&quality) {
        return Err(invalid("JPEG quality must be between 1 and 100"));
    }
    if input.device() != Device::Cpu
        || input.f_kind()? != Kind::Uint8
        || !matches!(input.size().as_slice(), [1 | 3, _, _])
    {
        return Err(invalid(
            "JPEG encoding requires a CPU Uint8 CHW tensor with one or three channels",
        ));
    }
    let image = as_image(input)?;
    let mut bytes = Vec::new();
    ::image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality as u8)
        .encode(image.as_bytes(), image.width(), image.height(), image.color())
        .map_err(codec_error)?;
    Tensor::f_from_slice(&bytes)
}

/// Encodes a nonempty batch of JPEG images.
pub fn encode_jpeg_batch(inputs: &[Tensor], quality: i64) -> Result<Vec<Tensor>> {
    check_batch(inputs)?;
    if inputs.iter().any(|tensor| tensor.device() != inputs[0].device()) {
        return Err(invalid("JPEG batch tensors must be on the same device"));
    }
    #[cfg(feature = "cuda-jpeg")]
    if inputs[0].device().is_cuda() {
        return super::super::cuda_jpeg::encode_jpeg_batch(inputs, quality);
    }
    inputs.iter().map(|input| encode_jpeg(input, quality)).collect()
}

/// Encodes a CPU HW or CHW tensor as PNG bytes. Int32 samples are validated
/// to fit unsigned 16-bit PNG. Compression ranges from 0 to 9.
pub fn encode_png(input: &Tensor, compression_level: i64) -> Result<Tensor> {
    if !(0..=9).contains(&compression_level) {
        return Err(invalid("PNG compression level must be between 0 and 9"));
    }
    if input.device() != Device::Cpu {
        return Err(invalid("PNG encoding requires a CPU tensor"));
    }
    let input = if input.dim() == 2 { input.f_unsqueeze(0)? } else { input.shallow_clone() };
    let shape = input.size();
    let &[channels, h, w] = shape.as_slice() else {
        return Err(invalid("PNG encoding requires HW or CHW layout"));
    };
    let dimension = |n| {
        u32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("PNG dimensions must be positive and fit u32"))
    };
    let color = match channels {
        1 => png18::ColorType::Grayscale,
        2 => png18::ColorType::GrayscaleAlpha,
        3 => png18::ColorType::Rgb,
        4 => png18::ColorType::Rgba,
        _ => return Err(invalid("PNG encoding requires one to four channels")),
    };
    let interleaved = input.f_permute([1, 2, 0])?.f_reshape([-1])?;
    let (pixels, depth) = match input.f_kind()? {
        Kind::Uint8 => (cpu_bytes(&interleaved)?, png18::BitDepth::Eight),
        Kind::Int => {
            let values: Vec<i32> = Vec::try_from(&interleaved)?;
            let len = values
                .len()
                .checked_mul(2)
                .ok_or_else(|| invalid("PNG data exceeds address space"))?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(len).map_err(|e| invalid(e.to_string()))?;
            for sample in values {
                let pixel = u16::try_from(sample)
                    .map_err(|_| invalid("16-bit PNG samples must be in 0–65535"))?;
                bytes.extend(pixel.to_be_bytes());
            }
            (bytes, png18::BitDepth::Sixteen)
        }
        _ => return Err(invalid("PNG encoding requires Uint8 or Int32 samples")),
    };
    let mut output = Vec::new();
    {
        let mut encoder = png18::Encoder::new(&mut output, dimension(w)?, dimension(h)?);
        encoder.set_color(color);
        encoder.set_depth(depth);
        encoder.set_deflate_compression(if compression_level == 0 {
            png18::DeflateCompression::NoCompression
        } else {
            png18::DeflateCompression::Level(compression_level as u8)
        });
        let error = |error| external_error("encode PNG", error);
        encoder.write_header().map_err(error)?.write_image_data(&pixels).map_err(error)?;
    }
    Tensor::f_from_slice(&output)
}

/// Encodes a nonempty batch of PNG images, allowing different image sizes.
pub fn encode_png_batch(inputs: &[Tensor], compression_level: i64) -> Result<Vec<Tensor>> {
    check_batch(inputs)?;
    inputs.iter().map(|input| encode_png(input, compression_level)).collect()
}

pub fn write_jpeg(input: &Tensor, path: impl AsRef<Path>, quality: i64) -> Result<()> {
    write_file(path, &encode_jpeg(input, quality)?)
}

pub fn write_png(input: &Tensor, path: impl AsRef<Path>, compression_level: i64) -> Result<()> {
    write_file(path, &encode_png(input, compression_level)?)
}

pub(super) fn decode_dynamic(bytes: &[u8]) -> Result<DynamicImage> {
    if heif::format(bytes).is_some() {
        return heif::decode(bytes);
    }
    ::image::load_from_memory(bytes).map_err(codec_error)
}

fn decode_raster(
    bytes: &[u8],
    format: ImageFormat,
    mode: ImageReadMode,
    apply_exif_orientation: bool,
) -> Result<Tensor> {
    let mut image = ::image::load_from_memory_with_format(bytes, format).map_err(codec_error)?;
    if apply_exif_orientation {
        image = orientation::apply(image, bytes, format);
    }
    convert(image, mode, Some(format))
}

fn convert(img: DynamicImage, mode: ImageReadMode, format: Option<ImageFormat>) -> Result<Tensor> {
    if mode == ImageReadMode::Unchanged {
        return pil_to_tensor(&img);
    }
    let channels = img.color().channel_count();
    let gray = matches!(mode, ImageReadMode::Gray | ImageReadMode::GrayAlpha);
    let alpha = matches!(mode, ImageReadMode::GrayAlpha | ImageReadMode::RgbAlpha);
    let wide = img.color().bytes_per_pixel() == 2 * channels;
    if !gray {
        let out = match (wide, alpha) {
            (false, false) => DynamicImage::ImageRgb8(img.into_rgb8()),
            (false, true) => DynamicImage::ImageRgba8(img.into_rgba8()),
            (true, false) => DynamicImage::ImageRgb16(img.into_rgb16()),
            (true, true) => DynamicImage::ImageRgba16(img.into_rgba16()),
        };
        return pil_to_tensor(&out);
    }

    // PNG's default libpng RGB-to-gray path truncates the result. Other
    // formats use rounded Rec. 601 luminance when RGB conversion is needed.
    let offset = if format == Some(ImageFormat::Png) { 0 } else { 500 };
    let luma = |r: u32, g: u32, b: u32| (299 * r + 587 * g + 114 * b + offset) / 1000;
    let (w, h) = (img.width(), img.height());
    let gray = match (wide, alpha) {
        (false, false) => DynamicImage::ImageLuma8(GrayImage::from_fn(w, h, {
            let img = img.into_rgb8();
            move |x, y| {
                let [r, g, b] = img.get_pixel(x, y).0.map(u32::from);
                ::image::Luma([luma(r, g, b) as u8])
            }
        })),
        (false, true) => DynamicImage::ImageLumaA8(GrayAlphaImage::from_fn(w, h, {
            let img = img.into_rgba8();
            move |x, y| {
                let [r, g, b, a] = img.get_pixel(x, y).0.map(u32::from);
                ::image::LumaA([luma(r, g, b) as u8, a as u8])
            }
        })),
        (true, false) => DynamicImage::ImageLuma16(ImageBuffer::from_fn(w, h, {
            let img = img.into_rgb16();
            move |x, y| {
                let [r, g, b] = img.get_pixel(x, y).0.map(u32::from);
                ::image::Luma([luma(r, g, b) as u16])
            }
        })),
        (true, true) => DynamicImage::ImageLumaA16(ImageBuffer::from_fn(w, h, {
            let img = img.into_rgba16();
            move |x, y| {
                let [r, g, b, a] = img.get_pixel(x, y).0.map(u32::from);
                ::image::LumaA([luma(r, g, b) as u16, a as u16])
            }
        })),
    };
    pil_to_tensor(&gray)
}

fn cpu_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    if tensor.dim() != 1 || tensor.device() != Device::Cpu || tensor.f_kind()? != Kind::Uint8 {
        return Err(invalid("expected a one-dimensional CPU Uint8 byte tensor"));
    }
    Vec::<u8>::try_from(tensor)
}

fn check_batch(inputs: &[Tensor]) -> Result<()> {
    if inputs.is_empty() {
        return Err(invalid("image batch must contain at least one tensor"));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> RthError {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into()).into()
}
