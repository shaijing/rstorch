use image::{Delay, Frame, Rgba, RgbaImage};
use rth::{Device, Kind, Result, Tensor};
use rth_vision::io::image::{
    self as codec, ImageReadMode as Mode, decode_gif, decode_gif_animation, decode_image,
    decode_jpeg, decode_jpeg_batch, decode_png, decode_webp, encode_jpeg, encode_jpeg_batch,
    encode_png, encode_png_batch, read_file, read_image, write_file,
};

fn bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    Vec::try_from(tensor.reshape([-1]))
}

#[test]
fn image_bytes_roundtrip_noncontiguous_and_png_compression() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let source = folder.path().join("源.bin");
    let target = folder.path().join("复本.bin");
    std::fs::write(&source, [0u8, 1, 127, 255, 0])?;
    let data = read_file(&source)?;
    assert_eq!(data.device(), Device::Cpu);
    let strided = Tensor::stack(&[&data, &data], 1).select(1, 1);
    assert!(!strided.is_contiguous());
    write_file(&target, &strided)?;
    assert_eq!(std::fs::read(&target)?, [0, 1, 127, 255, 0]);
    assert!(write_file(&target, &data.view([1, 5])).is_err());

    let rgb = Tensor::from_slice(&[255u8, 0, 0, 0, 255, 0, 0, 0, 255]).view([3, 1, 3]);
    let raw = encode_png(&rgb, 0)?;
    let compressed = encode_png(&rgb, 9)?;
    assert!(decode_png(&raw, Mode::Unchanged, false)?.equal(&rgb));
    assert!(decode_png(&compressed, Mode::Rgb, false)?.equal(&rgb));
    assert_eq!(bytes(&decode_png(&compressed, Mode::Gray, false)?)?, [76, 149, 29]);
    let rgba = decode_png(&compressed, Mode::RgbAlpha, false)?;
    assert_eq!(rgba.size(), [4, 1, 3]);
    assert_eq!(bytes(&rgba.select(0, 3))?, [255; 3]);
    assert!(encode_png(&rgb, -1).is_err());
    assert!(encode_png(&rgb, 10).is_err());
    assert!(decode_jpeg(&raw, Mode::Unchanged, false).is_err());
    assert!(decode_png(&Tensor::from_slice(b"not a PNG"), Mode::Unchanged, false).is_err());
    Ok(())
}

#[test]
fn sixteen_bit_png_keeps_gray_and_alpha_samples() -> Result<()> {
    let gray = Tensor::from_slice(&[0i32, 32768, 65535, 314]).view([2, 2]);
    let alpha = Tensor::from_slice(&[65535i32, 12345, 0, 41900]).view([2, 2]);
    let samples = Tensor::stack(&[&gray, &alpha], 0);
    let batch = encode_png_batch(&[gray.shallow_clone(), samples.shallow_clone()], 6)?;
    let decoded = decode_image(&batch[0], Mode::Unchanged, false)?;
    assert_eq!(decoded.kind(), Kind::Int);
    assert!(decoded.equal(&gray.unsqueeze(0)));
    let decoded = decode_png(&batch[1], Mode::GrayAlpha, true)?;
    assert!(decoded.equal(&samples));
    let rgba = decode_png(&batch[1], Mode::Rgba, false)?;
    assert_eq!(rgba.size(), [4, 2, 2]);
    assert_eq!(rgba.kind(), Kind::Int);
    assert!(rgba.select(0, 2).equal(&gray));
    assert!(rgba.select(0, 3).equal(&alpha));
    assert!(encode_png(&Tensor::from_slice(&[-1i32]).view([1, 1]), 6).is_err());
    assert!(encode_png(&Tensor::from_slice(&[65536i32]).view([1, 1]), 6).is_err());
    Ok(())
}

fn orientation_tiff(value: u16) -> Vec<u8> {
    let mut exif = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    exif.extend(value.to_le_bytes());
    exif.extend([0; 6]);
    exif
}

#[test]
fn png_and_jpeg_apply_exif_only_when_requested() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().join("orientation.png");
    let pixels = [10u8, 20, 30, 40, 50, 60];
    let mut buffer = Vec::new();
    {
        let mut encoder = png18::Encoder::new(&mut buffer, 3, 2);
        encoder.set_color(png18::ColorType::Grayscale);
        encoder.set_depth(png18::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_chunk(png18::chunk::eXIf, &orientation_tiff(6)).unwrap();
        writer.write_image_data(&pixels).unwrap();
    }
    std::fs::write(&path, buffer)?;
    let png_plain = read_image(&path, Mode::Gray, false)?;
    let png_rotated = read_image(&path, Mode::Gray, true)?;
    assert_eq!(png_plain.size(), [1, 2, 3]);
    assert_eq!(png_rotated.size(), [1, 3, 2]);
    assert_eq!(bytes(&png_rotated)?, [40, 10, 50, 20, 60, 30]);

    let gray = Tensor::from_slice(&pixels).view([1, 2, 3]);
    let encoded = bytes(&encode_jpeg(&gray, 95)?)?;
    let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
    let tiff = orientation_tiff(6);
    jpeg.extend(((2 + 6 + tiff.len()) as u16).to_be_bytes());
    jpeg.extend(*b"Exif\0\0");
    jpeg.extend(tiff);
    jpeg.extend_from_slice(&encoded[2..]);
    let tensor = Tensor::f_from_slice(&jpeg)?;
    let plain = decode_jpeg(&tensor, Mode::Unchanged, false)?;
    let rotated = decode_image(&tensor, Mode::Gray, true)?;
    assert_eq!(plain.size(), [1, 2, 3]);
    assert!(rotated.equal(&plain.transpose(1, 2).flip([2])));
    Ok(())
}

#[test]
fn jpeg_batch_quality_and_modes() -> Result<()> {
    let gray = Tensor::full([1, 8, 9], 128i64, (Kind::Uint8, Device::Cpu));
    let rgb = gray.repeat([3, 1, 1]);
    let encoded = encode_jpeg_batch(&[gray.shallow_clone(), rgb], 100)?;
    let decoded = decode_jpeg_batch(&encoded, Mode::Unchanged, false)?;
    assert_eq!(decoded[0].size(), [1, 8, 9]);
    assert_eq!(decoded[1].size(), [3, 8, 9]);
    assert_eq!(bytes(&decoded[0])?, [128; 8 * 9]);
    let rgba = decode_jpeg(&encoded[0], Mode::RgbAlpha, false)?;
    assert_eq!(rgba.size(), [4, 8, 9]);
    assert_eq!(bytes(&rgba.select(0, 3))?, [255; 8 * 9]);
    assert!(encode_jpeg(&gray, 0).is_err());
    assert!(encode_jpeg(&gray, 101).is_err());
    assert!(decode_jpeg_batch(&[], Mode::Unchanged, false).is_err());
    assert!(encode_jpeg_batch(&[], 75).is_err());
    Ok(())
}

#[test]
fn gif_returns_frame_stack_and_animation_timings() -> Result<()> {
    let mut gif = Vec::new();
    {
        let mut encoder = image::codecs::gif::GifEncoder::new(&mut gif);
        for (pixel, milliseconds) in [(Rgba([255, 0, 0, 255]), 20), (Rgba([0, 255, 0, 255]), 80)] {
            let frame = Frame::from_parts(
                RgbaImage::from_pixel(2, 3, pixel),
                0,
                0,
                Delay::from_numer_denom_ms(milliseconds, 1),
            );
            encoder.encode_frame(frame).unwrap();
        }
    }
    let encoded = Tensor::from_slice(&gif);
    let output = decode_gif(&encoded)?;
    assert_eq!(output.size(), [2, 3, 3, 2]);
    assert_eq!(bytes(&output.get(0).get(0))?, [255; 6]);
    assert_eq!(bytes(&output.get(1).get(1))?, [255; 6]);
    assert!(output.equal(&decode_image(&encoded, Mode::Unchanged, false)?));
    let animation = decode_gif_animation(&encoded, Mode::Unchanged)?;
    assert_eq!(animation.frames.size(), [2, 4, 3, 2]);
    assert_eq!(animation.durations.iter().map(|d| d.as_millis()).collect::<Vec<_>>(), [20, 80]);

    let mut gif = Vec::new();
    image::codecs::gif::GifEncoder::new(&mut gif)
        .encode_frame(Frame::new(RgbaImage::from_pixel(2, 3, Rgba([9, 8, 7, 255]))))
        .unwrap();
    assert_eq!(decode_gif(&Tensor::from_slice(&gif))?.size(), [3, 3, 2]);
    Ok(())
}

#[test]
fn webp_preserves_alpha_and_can_drop_it() -> Result<()> {
    let mut webp = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut webp)
        .encode(&[255, 0, 0, 5, 0, 255, 0, 255], 2, 1, image::ColorType::Rgba8)
        .unwrap();
    let encoded = Tensor::from_slice(&webp);
    let rgba = decode_webp(&encoded, Mode::Unchanged)?;
    assert_eq!(rgba.size(), [4, 1, 2]);
    assert_eq!(bytes(&rgba.select(0, 3))?, [5, 255]);
    let rgb = decode_webp(&encoded, Mode::Rgb)?;
    assert_eq!(rgb.size(), [3, 1, 2]);
    assert_eq!(bytes(&rgb.select(0, 0))?, [255, 0]);
    assert!(rgba.equal(&decode_image(&encoded, Mode::Unchanged, false)?));
    Ok(())
}

#[test]
fn avif_decodes_eight_and_ten_bit_images() -> Result<()> {
    // ffmpeg/libaom encodings of a synthesized 8x6 image with all channels 144.
    let fixtures: [(&[u8], Kind); 2] = [
        (include_bytes!("fixtures/image_codecs/rgb-8.avif"), Kind::Uint8),
        (include_bytes!("fixtures/image_codecs/rgb-10.avif"), Kind::Int),
    ];
    for (data, kind) in fixtures {
        let encoded = Tensor::from_slice(data);
        let decoded = codec::decode_avif(&encoded, Mode::Rgb)?;
        assert_eq!(decoded.size(), [3, 6, 8]);
        assert_eq!(decoded.kind(), kind);
        assert!(decoded.equal(&decode_image(&encoded, Mode::Rgb, true)?));
        assert!(codec::decode_heic(&encoded, Mode::Rgb).is_err());
        let sample = decoded.int64_value(&[0, 0, 0]);
        let reference = if kind == Kind::Uint8 { 144 } else { 144 * 257 };
        assert!((sample - reference).abs() < if kind == Kind::Uint8 { 10 } else { 2500 });
    }
    Ok(())
}

#[test]
fn heic_decodes_rgb_and_alpha_without_a_system_codec() -> Result<()> {
    // pillow-heif quality 100 encoding of a synthesized 8x6 RGBA image.
    let encoded = Tensor::from_slice(include_bytes!("fixtures/image_codecs/rgba.heic"));
    let rgba = codec::decode_heic(&encoded, Mode::Unchanged)?;
    assert_eq!(rgba.size(), [4, 6, 8]);
    assert_eq!(rgba.kind(), Kind::Uint8);
    for (c, expected) in [25, 144, 224, 32].into_iter().enumerate() {
        assert!((rgba.int64_value(&[c as i64, 0, 0]) - expected).abs() <= 3);
    }
    let rgb = decode_image(&encoded, Mode::Rgb, false)?;
    assert!(rgba.narrow(0, 0, 3).equal(&rgb));
    assert!(codec::decode_avif(&encoded, Mode::Rgb).is_err());
    Ok(())
}

#[test]
fn image_errors_keep_paths_and_native_causes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let corrupt = directory.path().join("broken.png");
    std::fs::write(&corrupt, b"invalid image")?;
    let err = anyhow::Error::new(codec::load_dir(directory.path(), 2, 2).unwrap_err());
    assert!(format!("{err:#}").contains("broken.png"));
    assert!(err.chain().any(|cause| cause.is::<image::ImageError>()));

    let missing = directory.path().join("missing.png");
    let err = anyhow::Error::new(read_image(&missing, Mode::Rgb, false).unwrap_err());
    assert!(format!("{err:#}").contains("missing.png"));
    assert!(
        err.chain()
            .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
            .any(|cause| cause.kind() == std::io::ErrorKind::NotFound)
    );

    let good = directory.path().join("good.png");
    codec::save(&Tensor::zeros([3, 2, 2], (Kind::Uint8, Device::Cpu)), &good)?;
    assert_eq!(codec::load_dir(directory.path(), 2, 2)?.size(), [1, 3, 2, 2]);
    Ok(())
}
