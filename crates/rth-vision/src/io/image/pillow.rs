use std::io::Cursor;
use std::path::Path;

use ::image::{GrayImage, ImageBuffer, RgbaImage};
use rth::{Result, RthError};

use crate::error::{external_error, with_path};
use crate::transforms::{PaletteImage, PillowImage};

/// Reads an image while retaining supported Pillow modes and palette metadata.
pub fn read_pillow_image(path: impl AsRef<Path>) -> Result<PillowImage> {
    let path = path.as_ref();
    with_path("read Pillow image from", path, || decode_pillow_image(&std::fs::read(path)?))
}

/// Decodes bytes, preserving indexed PNG, CMYK JPEG/TIFF and signed or float
/// 32-bit grayscale TIFF. Other formats use the regular decoded image backend.
/// HSV images can be constructed directly from their component samples.
pub fn decode_pillow_image(bytes: &[u8]) -> Result<PillowImage> {
    let extended = match ::image::guess_format(bytes).ok() {
        Some(::image::ImageFormat::Png) => indexed_png(bytes)?,
        Some(::image::ImageFormat::Jpeg) => cmyk_jpeg(bytes)?,
        Some(::image::ImageFormat::Tiff) => extended_tiff(bytes)?,
        _ => None,
    };
    match extended {
        Some(image) => Ok(image),
        None => Ok(super::codecs::decode_dynamic(bytes)?.into()),
    }
}

fn invalid(message: &str) -> RthError {
    RthError::FileFormat(message.into())
}

fn indexed_png(bytes: &[u8]) -> Result<Option<PillowImage>> {
    let decode_error = |err| external_error("decode indexed PNG", err);
    let mut reader = png::Decoder::new(Cursor::new(bytes)).read_info().map_err(decode_error)?;
    let info = reader.info();
    if info.color_type != png::ColorType::Indexed {
        return Ok(None);
    }
    let rgb = info.palette.as_deref().ok_or_else(|| invalid("indexed PNG has no palette"))?;
    let alpha = info.trns.as_deref().unwrap_or_default();
    if rgb.len() % 3 != 0 || rgb.len() / 3 > 256 || alpha.len() > rgb.len() / 3 {
        return Err(invalid("invalid PNG palette"));
    }
    let palette = rgb
        .chunks_exact(3)
        .enumerate()
        .map(|(i, rgb)| [rgb[0], rgb[1], rgb[2], alpha.get(i).copied().unwrap_or(255)])
        .collect();
    let size = reader.output_buffer_size().ok_or_else(|| invalid("indexed PNG is too large"))?;
    let mut packed = vec![0; size];
    let frame = reader.next_frame(&mut packed).map_err(decode_error)?;
    let bits = frame.bit_depth as usize;
    let per_byte = 8 / bits;
    let mask = ((1u16 << bits) - 1) as u8;
    let indices = packed[..frame.buffer_size()]
        .chunks_exact(frame.line_size)
        .flat_map(|row| {
            (0..frame.width as usize).map(move |x| {
                let shift = 8 - (x % per_byte + 1) * bits;
                (row[x / per_byte] >> shift) & mask
            })
        })
        .collect();
    let indices = GrayImage::from_raw(frame.width, frame.height, indices)
        .ok_or_else(|| invalid("invalid indexed PNG storage"))?;
    Ok(Some(PillowImage::Palette(PaletteImage::new(indices, palette)?)))
}

fn cmyk_jpeg(bytes: &[u8]) -> Result<Option<PillowImage>> {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let decode_error = |err| external_error("decode CMYK JPEG", err);
    decoder.read_info().map_err(decode_error)?;
    let info = decoder.info().ok_or_else(|| invalid("JPEG has no image metadata"))?;
    if info.pixel_format != jpeg_decoder::PixelFormat::CMYK32 {
        return Ok(None);
    }
    let samples = decoder.decode().map_err(decode_error)?;
    Ok(Some(cmyk(u32::from(info.width), u32::from(info.height), samples)?))
}

fn extended_tiff(bytes: &[u8]) -> Result<Option<PillowImage>> {
    use tiff::ColorType;
    use tiff::decoder::{Decoder, DecodingResult};

    let decode_error = |err| external_error("decode TIFF Pillow mode", err);
    let mut decoder = Decoder::new(Cursor::new(bytes)).map_err(decode_error)?;
    let color = decoder.colortype().map_err(decode_error)?;
    if !matches!(color, ColorType::Gray(32) | ColorType::CMYK(8)) {
        return Ok(None);
    }
    let (width, height) = decoder.dimensions().map_err(decode_error)?;
    let samples = decoder.read_image().map_err(decode_error)?;
    let image = match (color, samples) {
        (ColorType::Gray(32), DecodingResult::I32(samples)) => {
            ImageBuffer::from_raw(width, height, samples).map(PillowImage::I32)
        }
        (ColorType::Gray(32), DecodingResult::F32(samples)) => {
            ImageBuffer::from_raw(width, height, samples).map(PillowImage::F32)
        }
        (ColorType::CMYK(8), DecodingResult::U8(samples)) => {
            return Ok(Some(cmyk(width, height, samples)?));
        }
        _ => return Err(invalid("unsupported TIFF sample format for this Pillow mode")),
    };
    image.map(Some).ok_or_else(|| invalid("invalid TIFF grayscale storage"))
}

fn cmyk(width: u32, height: u32, samples: Vec<u8>) -> Result<PillowImage> {
    RgbaImage::from_raw(width, height, samples)
        .map(PillowImage::Cmyk)
        .ok_or_else(|| invalid("invalid CMYK image storage"))
}
