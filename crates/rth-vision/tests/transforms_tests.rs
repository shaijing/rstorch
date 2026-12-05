use image::{DynamicImage, GrayImage, RgbImage, RgbaImage};
use rand::{SeedableRng, rngs::StdRng};
use rth::{Kind, Result, Tensor};
use rth_vision::transforms::functional as f;
use rth_vision::transforms::{
    CenterCrop, Compose, InterpolationMode as Mode, Normalize, PaddingMode, RandomHorizontalFlip,
    RandomResizedCrop, Resize, Size, ToTensor, Transform, TransformExt, v2,
};

fn bytes(t: &Tensor) -> Result<Vec<u8>> {
    Vec::try_from(t.f_reshape([-1])?)
}

fn sample_rgb() -> DynamicImage {
    let values = (0..36).map(|i| (i * 37 + 13) as u8).collect();
    DynamicImage::ImageRgb8(RgbImage::from_raw(4, 3, values).unwrap())
}

// Expected bytes were obtained from torchvision 0.28's PIL functional.resize.
#[test]
fn pil_resize_matches_torchvision_with_each_filter() -> Result<()> {
    let img = sample_rgb();
    let cases = [
        (
            Mode::Nearest,
            [13, 50, 87, 235, 16, 53, 90, 127, 164, 133, 170, 207, 99, 136, 173, 210, 247, 28],
        ),
        (
            Mode::Bilinear,
            [88, 125, 95, 155, 112, 149, 108, 97, 134, 163, 153, 122, 150, 107, 144, 135, 172, 97],
        ),
        (
            Mode::Bicubic,
            [77, 127, 89, 160, 113, 153, 104, 89, 134, 171, 156, 118, 148, 101, 148, 133, 183, 94],
        ),
        (
            Mode::Box,
            [107, 144, 53, 146, 119, 156, 56, 93, 130, 133, 170, 207, 172, 81, 118, 210, 247, 28],
        ),
        (
            Mode::Hamming,
            [71, 108, 85, 161, 106, 143, 93, 102, 139, 158, 167, 144, 155, 100, 137, 152, 189, 69],
        ),
        (
            Mode::Lanczos,
            [69, 131, 87, 163, 116, 158, 105, 83, 132, 177, 155, 108, 145, 98, 153, 129, 191, 100],
        ),
    ];
    for (mode, expected) in cases {
        let resized = f::pil::resize(&img, Size::exact(2, 3), mode)?;
        assert_eq!(resized.as_bytes(), expected, "{mode:?}");
    }
    let rgba = DynamicImage::ImageRgba8(
        RgbaImage::from_raw(3, 2, (0..24).map(|i| (i * 37 + 13) as u8).collect()).unwrap(),
    );
    assert_eq!(
        f::pil::resize(&rgba, Size::exact(3, 2), Mode::Bilinear)?.as_bytes(),
        [
            24, 60, 97, 84, 58, 95, 133, 109, 83, 119, 111, 98, 114, 89, 126, 123, 125, 163, 120,
            112, 158, 81, 119, 137
        ],
    );
    Ok(())
}

#[test]
fn tensor_resize_and_color_match_torchvision_functional() -> Result<()> {
    let img = f::pil_to_tensor(&sample_rgb())?;
    let batch = img.f_unsqueeze(0)?.f_expand([2, 3, 3, 4], false)?;
    let bilinear =
        [88, 154, 108, 163, 149, 135, 125, 111, 97, 152, 106, 172, 95, 148, 134, 122, 143, 97];
    let bicubic =
        [77, 159, 104, 170, 147, 133, 127, 113, 90, 156, 101, 183, 89, 153, 134, 118, 147, 94];
    for (mode, expected) in [(Mode::Bilinear, bilinear), (Mode::Bicubic, bicubic)] {
        let resized = f::resize(&batch, Size::exact(2, 3), mode, true)?;
        assert_eq!(resized.size(), [2, 3, 2, 3]);
        assert_eq!(bytes(&resized)?, expected.repeat(2));
    }
    assert_eq!(
        bytes(&f::adjust_hue(&img, 0.25)?)?,
        [
            87, 198, 163, 164, 19, 130, 241, 96, 207, 172, 173, 28, 13, 124, 235, 90, 238, 56, 167,
            22, 133, 244, 99, 247, 87, 198, 16, 164, 166, 130, 241, 96, 207, 25, 173, 175
        ],
    );
    assert_eq!(
        bytes(&f::gaussian_blur(&img, [3, 3], [0.9, 0.9])?)?,
        [
            99, 123, 133, 130, 128, 137, 135, 129, 157, 149, 132, 124, 136, 128, 111, 103, 131,
            125, 123, 132, 130, 127, 137, 161, 109, 131, 148, 140, 109, 130, 143, 137, 103, 129,
            142, 139
        ],
    );
    Ok(())
}

#[test]
fn crop_pad_and_affine_match_image_coordinates() -> Result<()> {
    let img = Tensor::from_slice(&[10u8, 20, 30, 40, 50, 60]).view([1, 2, 3]);
    assert_eq!(bytes(&f::center_crop(&img, 1, 4)?)?, [10, 20, 30, 0]);
    assert_eq!(bytes(&f::crop(&img, 6, 0, 2, 2)?)?, [0; 4]);
    let sym = f::pad(&img, [1, 1, 1, 1], PaddingMode::Symmetric)?;
    assert_eq!(
        bytes(&sym)?,
        [10, 10, 20, 30, 30, 10, 10, 20, 30, 30, 40, 40, 50, 60, 60, 40, 40, 50, 60, 60]
    );
    let decoded = DynamicImage::ImageLuma8(GrayImage::from_raw(3, 2, bytes(&img)?).unwrap());
    let padded = f::pil::pad(&decoded, [1, 1, 1, 1], PaddingMode::Symmetric)?;
    assert_eq!(padded.as_bytes(), bytes(&sym)?);
    let reflected = f::pad(&img, [1, 0, 1, 0], PaddingMode::Reflect)?;
    assert_eq!(bytes(&reflected)?, [20, 10, 20, 30, 20, 50, 40, 50, 60, 50]);
    assert_eq!(bytes(&f::pad(&img, [-1, 0, 1, 0], PaddingMode::Edge)?)?, [20, 30, 30, 50, 60, 60]);
    let shifted = f::affine(
        &img,
        f::Affine { translate: [1.0, 0.0], ..Default::default() },
        Mode::Nearest,
        Some(&[127.0]),
    )?;
    assert_eq!(bytes(&shifted)?, [127, 10, 20, 127, 40, 50]);
    let rotated = f::rotate(&img, 90.0, Mode::Nearest, true, None, None)?;
    assert_eq!(rotated.size(), [1, 4, 3]);
    assert_eq!(bytes(&rotated)?, [30, 30, 0, 30, 30, 0, 10, 10, 0, 10, 10, 0]);
    let square = Tensor::from_slice(&(1u8..=16).collect::<Vec<_>>()).view([1, 4, 4]);
    let perspective = f::perspective(
        &square,
        [[0., 0.], [3., 0.], [3., 3.], [0., 3.]],
        [[1., 0.], [3., 1.], [2., 3.], [0., 2.]],
        Mode::Bilinear,
        Some(&[127.0]),
    )?;
    assert_eq!(
        bytes(&perspective)?,
        [102, 26, 102, 127, 30, 6, 5, 67, 13, 11, 10, 127, 127, 56, 56, 127]
    );
    let erased = f::erase(&img, 0, 1, 2, 1, &Tensor::from(0u8))?;
    assert_eq!(bytes(&erased)?, [10, 0, 30, 40, 0, 60]);
    assert_eq!(bytes(&img)?, [10, 20, 30, 40, 50, 60]);
    Ok(())
}

#[test]
fn compose_joins_decoded_and_tensor_transforms() -> Result<()> {
    let img = DynamicImage::ImageLuma8(GrayImage::from_raw(2, 1, vec![0, 255]).unwrap());
    let preprocess = Compose::new(vec![
        Box::new(Resize::new(Size::exact(1, 2))),
        Box::new(CenterCrop::new(1, 2)),
        Box::new(RandomHorizontalFlip { p: 1.0 }),
    ])
    .then(ToTensor)
    .then(Normalize::new(vec![0.5], vec![0.5]));
    let out = preprocess.apply(&img)?;
    assert_eq!(out.size(), [1, 1, 2]);
    assert_eq!(Vec::<f32>::try_from(out.view([-1]))?, [1.0, -1.0]);

    let img = v2::ToImage.apply(&img)?;
    assert_eq!(img.kind(), Kind::Uint8);
    let out = v2::ToDtype::new(Kind::Float, true).apply(&img)?;
    assert_eq!(Vec::<f32>::try_from(out.view([-1]))?, [0.0, 1.0]);
    let signed = f::to_dtype(&img, Kind::Int16, true)?;
    assert_eq!(Vec::<i16>::try_from(signed.view([-1]))?, [0, 32640]);
    assert_eq!(bytes(&f::to_dtype(&signed, Kind::Uint8, true)?)?, [0, 255]);
    Ok(())
}

#[test]
fn seeded_random_crop_and_resize_are_reproducible() -> Result<()> {
    let img = f::pil_to_tensor(&sample_rgb())?;
    let crop = RandomResizedCrop::new(2, 3);
    let result = |seed| crop.apply_with_rng(&img, &mut StdRng::seed_from_u64(seed));
    assert_eq!(bytes(&result(42)?)?, bytes(&result(42)?)?);
    let capped = f::resize(
        &Tensor::zeros([3, 3, 4], (Kind::Uint8, rth::Device::Cpu)),
        Size::ShortEdge { size: 8, max_size: Some(9) },
        Mode::Nearest,
        false,
    )?;
    assert_eq!(capped.size(), [3, 7, 9]);
    assert!(f::resize(&img, Size::exact(0, 1), Mode::Bilinear, true).is_err());
    Ok(())
}

#[test]
fn image_helpers_decode_and_save_rgb_without_stb() -> Result<()> {
    let img = sample_rgb();
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let tensor = rth_vision::io::image::load_from_memory(png.get_ref())?;
    assert_eq!(bytes(&tensor)?, bytes(&f::pil_to_tensor(&img)?)?);
    assert_eq!(
        rth_vision::io::image::load_and_resize_from_memory(png.get_ref(), 2, 2)?.size(),
        [3, 2, 2]
    );
    let path =
        std::env::temp_dir().join(format!("rth-vision-transforms-{}.png", std::process::id()));
    let saved = rth_vision::io::image::save(&tensor, &path)
        .and_then(|()| rth_vision::io::image::load(&path));
    let _ = std::fs::remove_file(&path);
    assert_eq!(bytes(&saved?)?, bytes(&tensor)?);
    assert!(rth_vision::io::image::load_from_memory(b"invalid image").is_err());
    Ok(())
}

#[test]
fn v2_resize_uses_native_uint8_filters() -> Result<()> {
    let image = f::pil_to_tensor(&sample_rgb())?;
    let out = v2::functional::resize(&image, Size::exact(2, 3), Mode::Bicubic, true)?;
    assert_eq!(
        bytes(&out)?,
        [77, 160, 104, 171, 148, 133, 127, 113, 89, 156, 101, 183, 89, 153, 134, 118, 148, 94],
    );
    let mut resize = v2::Resize::new(Size::exact(2, 3));
    resize.interpolation = Mode::Lanczos;
    assert_eq!(
        bytes(&resize.apply(&image)?)?,
        [69, 163, 105, 177, 145, 129, 131, 116, 83, 155, 98, 191, 87, 158, 132, 108, 153, 100],
    );
    Ok(())
}
