use image::{DynamicImage, GrayImage, ImageBuffer, RgbImage, RgbaImage};
use rth::{Kind, Tensor};
use rth_vision::transforms::functional as f;
use rth_vision::transforms::{ColorJitter, InterpolationMode, PilImageMode, ToPILImage, Transform};

fn reference_image() -> DynamicImage {
    DynamicImage::ImageRgb8(
        RgbImage::from_raw(
            3,
            2,
            vec![255, 20, 77, 0, 128, 255, 2, 3, 4, 123, 250, 149, 55, 9, 210, 8, 8, 8],
        )
        .unwrap(),
    )
}

#[test]
fn native_decoded_round_trip_preserves_channel_order_and_alpha() -> rth::Result<()> {
    let rgba = DynamicImage::ImageRgba8(
        RgbaImage::from_raw(2, 1, vec![100, 200, 50, 0, 10, 20, 30, 12]).unwrap(),
    );
    let tensor = f::pil_to_tensor(&rgba)?;
    assert_eq!(tensor.size(), [4, 1, 2]);
    assert_eq!(ToPILImage::default().apply(&tensor)?.as_bytes(), rgba.as_bytes());
    assert_eq!(f::pil::rgb(&rgba).as_bytes(), &[100, 200, 50, 10, 20, 30]);
    assert_eq!(f::rgb(&tensor)?.size(), [3, 1, 2]);
    let gray = DynamicImage::ImageLuma8(GrayImage::from_raw(2, 1, vec![27, 129]).unwrap());
    assert_eq!(f::pil::rgb(&gray).as_bytes(), &[27, 27, 27, 129, 129, 129]);
    let float = Tensor::from_slice(&[-0.1f32, 0.5, 1.2]).view([1, 3]);
    assert_eq!(f::to_pil_image(&float, None)?.as_bytes(), &[231, 127, 50]);
    let noncontiguous = tensor.transpose(1, 2);
    assert_eq!(f::to_pil_image(&noncontiguous, Some(PilImageMode::Rgba))?.height(), 2);
    assert!(f::to_pil_image(&tensor, Some(PilImageMode::Rgb)).is_err());
    Ok(())
}

#[test]
fn unsigned_sixteen_bit_conversion_preserves_all_samples() -> rth::Result<()> {
    let image = DynamicImage::ImageLuma16(
        ImageBuffer::from_raw(2, 2, vec![32768, 65535, 2, 4096]).unwrap(),
    );
    let tensor = f::pil_to_tensor(&image)?;
    assert_eq!(tensor.f_kind()?, Kind::Int);
    assert_eq!(Vec::<i32>::try_from(tensor.reshape([-1]))?, [32768, 65535, 2, 4096]);
    assert_eq!(f::to_pil_image(&tensor, None)?.into_luma16().into_raw(), [32768, 65535, 2, 4096]);
    assert!(f::to_tensor(&image)?.equal(&tensor));
    let scaled = f::to_decoded_dtype(&image, Kind::Float, true)?;
    assert_eq!(
        Vec::<f32>::try_from(scaled.reshape([-1]))?,
        [32768. / 65535., 1., 2. / 65535., 4096. / 65535.]
    );
    let half = f::to_unsigned16_dtype(&tensor, Kind::Half, true)?;
    assert_eq!(half.double_value(&[0, 0, 1]), 1.);
    let wrapped = f::PillowImage::from(image.clone());
    let dtype = rth_vision::transforms::v2::ToDtype::new(Kind::Float, true);
    assert!(dtype.apply(&wrapped)?.equal(&scaled));
    assert!(rth_vision::transforms::presets::ObjectDetection.apply(&wrapped)?.equal(&scaled));
    let typed = rth_vision::transforms::v2::ToTypedImage.apply(&wrapped)?;
    assert!(typed.is_unsigned_16bit());
    let converted = dtype.apply(&typed)?;
    assert!(converted.tensor().equal(&scaled));
    assert!(!converted.is_unsigned_16bit());
    let sample = rth_vision::tv_tensors::Sample::new(typed).crop(0, 1, 2, 1)?;
    let converted = dtype.apply(&sample)?;
    assert!(converted.image().tensor().equal(&scaled.narrow(2, 1, 1)));
    let crop = f::pil::crop(&image, 0, 1, 2, 1)?.into_luma16().into_raw();
    assert_eq!(crop, [65535, 4096]);
    assert!(f::to_pil_image(&Tensor::from_slice(&[65536i32]).view([1, 1]), None).is_err());
    Ok(())
}

#[test]
fn decoded_color_matches_local_torchvision() -> rth::Result<()> {
    let img = reference_image();
    let cases = [
        (
            f::pil::adjust_brightness(&img, 0.52)?,
            [132, 10, 40, 0, 66, 132, 1, 1, 2, 63, 130, 77, 28, 4, 109, 4, 4, 4],
        ),
        (
            f::pil::adjust_contrast(&img, 0.65)?,
            [192, 39, 77, 26, 110, 192, 28, 28, 29, 106, 189, 123, 62, 32, 163, 32, 32, 32],
        ),
        (
            f::pil::adjust_saturation(&img, 0.35)?,
            [152, 70, 90, 67, 112, 156, 2, 3, 3, 173, 218, 182, 49, 33, 103, 8, 8, 8],
        ),
        (
            f::pil::adjust_hue(&img, -0.18)?,
            [180, 20, 255, 0, 255, 108, 2, 4, 3, 234, 250, 124, 9, 179, 210, 8, 8, 8],
        ),
        (
            f::pil::autocontrast(&img)?,
            [255, 17, 74, 0, 129, 255, 2, 0, 0, 123, 255, 147, 55, 6, 209, 8, 5, 4],
        ),
        (
            f::pil::adjust_gamma(&img, 1.5, 0.8)?,
            [204, 4, 33, 0, 72, 204, 0, 0, 0, 68, 198, 91, 20, 1, 153, 1, 1, 1],
        ),
        (
            f::pil::gaussian_blur(&img, [3, 3], [0.7, 0.7])?,
            [126, 100, 161, 56, 71, 161, 12, 36, 102, 117, 114, 165, 57, 68, 159, 17, 28, 100],
        ),
    ];
    for (output, expected) in cases {
        assert_eq!(output.as_bytes(), expected);
    }
    assert_eq!(f::pil::rgb_to_grayscale(&img, 1)?.as_bytes(), &[97, 104, 3, 201, 46, 8]);
    let transform = ColorJitter { brightness: Some([0.52; 2]), ..Default::default() };
    assert_eq!(
        transform.apply(&img)?.as_bytes(),
        f::pil::adjust_brightness(&img, 0.52)?.as_bytes()
    );
    Ok(())
}

#[test]
fn decoded_warps_match_local_torchvision() -> rth::Result<()> {
    let img = reference_image();
    let fill = Some(&[20.0, 30.0, 40.0][..]);
    let affine = f::Affine { angle: 13.0, scale: 0.89, shear: [7.0, -4.0], ..Default::default() };
    let actual = f::pil::affine(&img, affine, InterpolationMode::Bilinear, fill)?;
    assert_eq!(
        actual.as_bytes(),
        &[216, 86, 97, 49, 107, 220, 1, 20, 38, 113, 216, 157, 45, 8, 171, 6, 6, 6]
    );
    let actual = f::pil::rotate(&img, 31.0, InterpolationMode::Bicubic, true, None, fill)?;
    assert_eq!((actual.width(), actual.height()), (5, 4));
    assert_eq!(
        actual.as_bytes(),
        &[
            20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40, 159, 64, 169,
            0, 101, 212, 3, 1, 0, 20, 30, 40, 20, 30, 40, 216, 118, 95, 78, 74, 224, 26, 0, 91, 20,
            30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40,
        ]
    );
    let start = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]];
    let end = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 1.0]];
    let actual = f::pil::perspective(&img, start, end, InterpolationMode::Bilinear, fill)?;
    assert_eq!(
        actual.as_bytes(),
        &[178, 52, 130, 0, 101, 201, 1, 37, 73, 125, 140, 156, 16, 68, 188, 4, 32, 72]
    );
    Ok(())
}

#[test]
fn decoded_alpha_warps_use_the_reference_fill_order() -> rth::Result<()> {
    let img = DynamicImage::ImageRgba8(RgbaImage::from_pixel(2, 2, image::Rgba([2, 4, 6, 40])));
    let params = f::Affine { translate: [1.0, 0.0], ..Default::default() };
    let fill = Some(&[120.0, 180.0, 240.0, 20.0][..]);
    let nearest = f::pil::affine(&img, params, InterpolationMode::Nearest, fill)?.into_rgba8();
    assert_eq!(nearest.get_pixel(0, 0).0, [120, 180, 240, 20]);
    let bilinear = f::pil::affine(&img, params, InterpolationMode::Bilinear, fill)?.into_rgba8();
    assert_eq!(bilinear.get_pixel(0, 0).0, [255, 255, 255, 20]);
    let mode = f::pil::adjust_hue(&img, 0.1)?.into_rgba8();
    assert_eq!(mode.get_pixel(0, 0).0, [2, 2, 6, 255]);
    Ok(())
}

#[test]
fn typed_color_and_dtype_conversion_keep_annotations() -> rth::Result<()> {
    use rth_vision::transforms::v2::{Rgb, ToDtype, ToPureTensor, ToTypedImage};
    use rth_vision::tv_tensors::{Mask, Sample, Video};

    let gray = Tensor::from_slice(&[255u8, 64]).view([1, 2]);
    let img = ToTypedImage.apply(&gray)?;
    assert_eq!(img.tensor().size(), [1, 1, 2]);
    let mask = Mask::new(Tensor::from_slice(&[2i64, 4]).view([1, 2]))?;
    let sample = Sample::new(img).with_semantic_mask(mask)?;
    let output = Rgb.apply(&sample)?;
    let output = ToDtype::new(Kind::Float, true).apply(&output)?;
    assert_eq!(output.canvas_size(), [1, 2]);
    let plain = ToPureTensor.apply(output.image())?;
    assert_eq!(plain.size(), [3, 1, 2]);
    assert_eq!(plain.double_value(&[2, 0, 0]), 1.0);
    assert_eq!(output.semantic_mask().unwrap().tensor().int64_value(&[0, 1]), 4);
    let video = Video::new(Tensor::from_slice(&[255u8, 0, 64, 128]).view([2, 1, 1, 2]))?;
    let video = Rgb.apply(&video)?;
    assert_eq!(ToPureTensor.apply(&video)?.size(), [2, 3, 1, 2]);
    Ok(())
}

#[test]
fn decoded_nearest_rotation_matches_pillow_fixed_point_coordinates() -> rth::Result<()> {
    let img = DynamicImage::ImageLuma8(GrayImage::from_raw(5, 4, (1..=20).collect()).unwrap());
    let result = f::pil::rotate(&img, 37.0, InterpolationMode::Nearest, false, None, None)?;
    assert_eq!(
        result.as_bytes(),
        &[0, 3, 4, 10, 15, 2, 3, 8, 14, 15, 6, 7, 13, 18, 19, 0, 11, 17, 18, 0]
    );
    Ok(())
}
