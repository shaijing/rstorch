//! JPEG APP1, PNG eXIf and WebP EXIF orientation for the raster decode path.

use ::image::{DynamicImage, ImageFormat};

pub(super) fn apply(img: DynamicImage, bytes: &[u8], format: ImageFormat) -> DynamicImage {
    let data = match format {
        ImageFormat::Jpeg => jpeg_exif(bytes),
        ImageFormat::Png => png_exif(bytes),
        ImageFormat::WebP => webp_exif(bytes),
        _ => None,
    };
    match data.and_then(tiff_orientation).unwrap_or(1) {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate90().flipv(),
        8 => img.rotate270(),
        _ => img,
    }
}

fn jpeg_exif(bytes: &[u8]) -> Option<&[u8]> {
    let mut remaining = bytes.strip_prefix(b"\xff\xd8")?;
    while let Some(marker) = remaining.strip_prefix(b"\xff") {
        let marker = marker.iter().position(|byte| *byte != 0xff).map(|n| &marker[n..])?;
        let (&kind, segment) = marker.split_first()?;
        if matches!(kind, 0xda | 0xd9 | 0x00) {
            break;
        }
        if matches!(kind, 0x01 | 0xd0..=0xd7) {
            remaining = segment;
            continue;
        }
        let length = usize::from(u16::from_be_bytes(segment.get(..2)?.try_into().ok()?));
        let body = segment.get(2..length)?;
        if kind == 0xe1 {
            if let Some(exif) = body.strip_prefix(b"Exif\0\0") {
                return Some(exif);
            }
        }
        remaining = segment.get(length..)?;
    }
    None
}

fn png_exif(bytes: &[u8]) -> Option<&[u8]> {
    let mut remaining = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n")?;
    while !remaining.is_empty() {
        let length =
            usize::try_from(u32::from_be_bytes(remaining.get(..4)?.try_into().ok()?)).ok()?;
        let kind = remaining.get(4..8)?;
        let end = 8usize.checked_add(length)?;
        let body = remaining.get(8..end)?;
        if kind == b"eXIf" {
            return Some(body);
        }
        if kind == b"IEND" {
            break;
        }
        remaining = remaining.get(end.checked_add(4)?..)?;
    }
    None
}

fn webp_exif(bytes: &[u8]) -> Option<&[u8]> {
    let mut remaining = bytes.strip_prefix(b"RIFF")?.get(4..)?.strip_prefix(b"WEBP")?;
    while !remaining.is_empty() {
        let kind = remaining.get(..4)?;
        let length =
            usize::try_from(u32::from_le_bytes(remaining.get(4..8)?.try_into().ok()?)).ok()?;
        let end = 8usize.checked_add(length)?;
        let body = remaining.get(8..end)?;
        if kind == b"EXIF" {
            return Some(body.strip_prefix(b"Exif\0\0").unwrap_or(body));
        }
        remaining = remaining.get(end.checked_add(length % 2)?..)?;
    }
    None
}

fn tiff_orientation(data: &[u8]) -> Option<u16> {
    let little = match data.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let word = |offset: usize| {
        let bytes = data.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
        Some(if little { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) })
    };
    let long = |offset: usize| {
        let bytes = data.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
        Some(if little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) })
    };
    if word(2)? != 42 {
        return None;
    }
    let ifd = usize::try_from(long(4)?).ok()?;
    let entries = usize::from(word(ifd)?);
    let start = ifd.checked_add(2)?;
    let end = start.checked_add(entries * 12)?;
    data.get(start..end)?;
    for offset in (start..end).step_by(12) {
        if word(offset)? == 0x0112 && word(offset + 2)? == 3 && long(offset + 4)? == 1 {
            return word(offset + 8);
        }
    }
    None
}
