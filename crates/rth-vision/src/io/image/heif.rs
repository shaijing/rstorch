//! Primary HEIF and AVIF image decoding through the Rust heifer codecs.

use ::image::{DynamicImage, ImageBuffer, RgbImage, RgbaImage};
use rth::{Result, RthError};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Avif,
    Heic,
}

pub(super) fn format(bytes: &[u8]) -> Option<Format> {
    let mut remaining = bytes;
    // ISO-BMFF starts with a file-type box, possibly after padding.
    for _ in 0..8 {
        let size =
            usize::try_from(u32::from_be_bytes(remaining.get(..4)?.try_into().ok()?)).ok()?;
        let kind = remaining.get(4..8)?;
        let (header, size) = match size {
            0 => (8, remaining.len()),
            1 => (
                16,
                usize::try_from(u64::from_be_bytes(remaining.get(8..16)?.try_into().ok()?)).ok()?,
            ),
            size => (8, size),
        };
        let body = remaining.get(header..size)?;
        if kind == b"ftyp" {
            let brand = body.get(..4)?;
            let compatible = body.get(8..)?;
            let brands = || std::iter::once(brand).chain(compatible.chunks_exact(4));
            if brands().any(|b| matches!(b, b"avif" | b"avis")) {
                return Some(Format::Avif);
            }
            if brands().any(|b| {
                matches!(
                    b,
                    b"heic"
                        | b"heix"
                        | b"hevc"
                        | b"hevx"
                        | b"heim"
                        | b"heis"
                        | b"hevm"
                        | b"hevs"
                        | b"mif1"
                        | b"msf1"
                )
            }) {
                return Some(Format::Heic);
            }
            return None;
        }
        if !matches!(kind, b"free" | b"skip" | b"wide") {
            return None;
        }
        remaining = remaining.get(size..)?;
    }
    None
}

pub(super) fn decode(bytes: &[u8]) -> Result<DynamicImage> {
    let error =
        |err: heifer::Error| RthError::FileFormat(format!("HEIF/AVIF decoding failed: {err}"));
    let info = heifer::read_info(bytes).map_err(error)?;
    let options = heifer::Options::new().with_max_pixels(64 * 1024 * 1024).with_max_threads(1);
    let result = if info.bit_depth <= 8 {
        let img = heifer::decode_rgba8(bytes, &options).map_err(error)?;
        if img.has_alpha {
            RgbaImage::from_raw(img.width, img.height, img.data).map(DynamicImage::ImageRgba8)
        } else {
            let rgb = img.data.chunks_exact(4).flat_map(|p| p[..3].iter().copied()).collect();
            RgbImage::from_raw(img.width, img.height, rgb).map(DynamicImage::ImageRgb8)
        }
    } else {
        let img = heifer::decode_with_options(bytes, &options).map_err(error)?;
        let max = (1u32 << img.bit_depth.clamp(9, 16)) - 1;
        let scale = |sample| ((u32::from(sample) * 65535) / max).min(65535) as u16;
        if img.has_alpha {
            let samples = img.data.into_iter().map(scale).collect::<Vec<_>>();
            ImageBuffer::from_raw(img.width, img.height, samples).map(DynamicImage::ImageRgba16)
        } else {
            let samples = img
                .data
                .chunks_exact(4)
                .flat_map(|pixel| pixel[..3].iter().copied())
                .map(scale)
                .collect::<Vec<_>>();
            ImageBuffer::from_raw(img.width, img.height, samples).map(DynamicImage::ImageRgb16)
        }
    };
    result.ok_or_else(|| {
        RthError::FileFormat("HEIF decoder returned invalid pixel dimensions".into())
    })
}
