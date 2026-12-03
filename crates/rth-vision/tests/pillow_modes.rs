use std::io::Cursor;

use rth::{Kind, Tensor};
use rth_vision::io::image::{decode_pillow_image, read_pillow_image};
use rth_vision::transforms::functional as f;
use rth_vision::transforms::{
    PilToTensor, PillowImage, PillowMode, ToPillowImage, ToTensor, Transform,
};

#[test]
fn indexed_png_preserves_packed_indices_and_transparency() -> anyhow::Result<()> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 3, 2);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_depth(png::BitDepth::Two);
        encoder.set_palette(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 8, 9, 10]);
        encoder.set_trns(vec![0, 128]);
        encoder.write_header()?.write_image_data(&[0b00_10_01_00, 0b11_01_00_00])?;
    }
    let img = decode_pillow_image(&bytes)?;
    let PillowImage::Palette(palette) = &img else { anyhow::bail!("expected indexed image") };
    let indices = PilToTensor.apply(&img)?;
    assert_eq!(indices.size(), [1, 2, 3]);
    assert_eq!(Vec::<u8>::try_from(indices.f_reshape([-1])?)?, [0, 2, 1, 3, 1, 0]);
    assert_eq!(
        palette.palette(),
        &[[255, 0, 0, 0], [0, 255, 0, 128], [0, 0, 255, 255], [8, 9, 10, 255],]
    );
    assert_eq!(palette.to_rgba8().get_pixel(2, 0).0, [0, 255, 0, 128]);
    let transform = ToPillowImage { mode: PillowMode::Palette(palette.palette()) };
    let copy = transform.apply(&indices)?;
    assert!(PilToTensor.apply(&copy)?.equal(&indices));
    let invalid = Tensor::from_slice(&[4u8]).f_view([1, 1])?;
    assert!(transform.apply(&invalid).is_err());
    assert_eq!(ToTensor.apply(&img)?.double_value(&[0, 1, 0]) as f32, 3.0 / 255.0);
    Ok(())
}

#[test]
fn hsv_and_cmyk_samples_round_trip_in_pillow_channel_order() -> rth::Result<()> {
    // Expected CHW order matches torchvision's pil_to_tensor for Pillow HSV and CMYK.
    for (mode, channels, samples) in [
        (PillowMode::Hsv, 3, vec![255u8, 3, 128, 7, 16, 61]),
        (PillowMode::Cmyk, 4, vec![255, 3, 128, 7, 16, 61, 9, 0]),
    ] {
        let tensor = Tensor::f_from_slice(&samples)?.f_view([channels, 1, 2])?;
        let image = f::to_pillow_image(&tensor, mode)?;
        assert!(f::pil_to_tensor(&image)?.equal(&tensor));
        let normalized = ToTensor.apply(&image)?;
        assert!(normalized.allclose(
            &tensor.f_to_kind(Kind::Float)?.f_div_scalar(255.)?,
            0.,
            0.,
            false
        ));
        if let PillowImage::Hsv(pixels) = &image {
            assert_eq!(pixels.as_raw(), &[255, 128, 16, 3, 7, 61]);
        }
        if let PillowImage::Cmyk(pixels) = &image {
            assert_eq!(pixels.as_raw(), &[255, 128, 16, 9, 3, 7, 61, 0]);
        }
    }
    Ok(())
}

#[test]
fn tiff_preserves_signed_float_and_cmyk_samples() -> anyhow::Result<()> {
    use tiff::encoder::{colortype, TiffEncoder};

    let signed = [i32::MIN, -100, 0, 65535, i32::MAX];
    let floats = [-12.5f32, 0., 0.125, 10., 5000.];
    let mut i = Cursor::new(Vec::new());
    TiffEncoder::new(&mut i)?.write_image::<colortype::GrayI32>(5, 1, &signed)?;
    let mut f32 = Cursor::new(Vec::new());
    TiffEncoder::new(&mut f32)?.write_image::<colortype::Gray32Float>(5, 1, &floats)?;
    let mut cmyk = Cursor::new(Vec::new());
    TiffEncoder::new(&mut cmyk)?.write_image::<colortype::CMYK8>(
        2,
        1,
        &[1, 2, 3, 4, 5, 6, 7, 8],
    )?;

    let img = decode_pillow_image(i.get_ref())?;
    assert!(matches!(img, PillowImage::I32(_)));
    let tensor = ToTensor.apply(&img)?;
    assert_eq!(tensor.f_kind()?, Kind::Int);
    assert_eq!(Vec::<i32>::try_from(tensor.f_reshape([-1])?)?, signed);
    assert!(f::pil_to_tensor(&f::to_pillow_image(&tensor, PillowMode::I32)?)?.equal(&tensor));

    let img = decode_pillow_image(f32.get_ref())?;
    assert!(matches!(img, PillowImage::F32(_)));
    let tensor = ToTensor.apply(&img)?;
    assert_eq!(tensor.f_kind()?, Kind::Float);
    assert_eq!(Vec::<f32>::try_from(tensor.f_reshape([-1])?)?, floats);
    assert!(f::pil_to_tensor(&f::to_pillow_image(&tensor, PillowMode::F32)?)?.equal(&tensor));

    let img = decode_pillow_image(cmyk.get_ref())?;
    assert!(matches!(img, PillowImage::Cmyk(_)));
    assert_eq!(
        Vec::<u8>::try_from(PilToTensor.apply(&img)?.f_reshape([-1])?)?,
        [1, 5, 2, 6, 3, 7, 4, 8]
    );
    Ok(())
}

#[test]
#[ignore = "requires Python with Pillow"]
fn cmyk_jpeg_and_grayscale_tiff_match_pillow() -> anyhow::Result<()> {
    use std::process::Command;
    let directory = tempfile::tempdir()?;
    let python = std::env::var_os("RTH_PILLOW_PYTHON").unwrap_or_else(|| "python3".into());
    let result = Command::new(python)
        .args([
            "-I",
            "-c",
            r#"
from PIL import Image
from pathlib import Path
import json, sys

root = Path(sys.argv[1])
reference = {}
for mode, suffix, values in [
    ("I", "tiff", [-2147483648, -17, 65535, 2147483647]),
    ("F", "tiff", [-2.5, 0.125, 2.25, 8192.5]),
    ("CMYK", "jpeg", [(16, 110, 200, 12)] * 4),
]:
    image = Image.new(mode, (2, 2))
    image.putdata(values)
    filename = f"{mode}.{suffix}"
    image.save(root / filename, quality=100)
    decoded = Image.open(root / filename)
    reference[filename] = [sample for channel in decoded.split() for sample in channel.getdata()]
print(json.dumps(reference))
"#,
        ])
        .arg(directory.path())
        .output()?;
    anyhow::ensure!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let reference: std::collections::HashMap<String, Vec<f64>> =
        serde_json::from_slice(&result.stdout)?;
    for (name, values) in reference {
        let image = read_pillow_image(directory.path().join(&name))?;
        let tensor = f::pil_to_tensor(&image)?.f_to_kind(Kind::Double)?.f_reshape([-1])?;
        assert_eq!(Vec::<f64>::try_from(tensor)?, values, "{name}");
    }
    Ok(())
}
