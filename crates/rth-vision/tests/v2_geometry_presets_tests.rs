use image::{DynamicImage, RgbImage};
use rand::{SeedableRng, rngs::StdRng};
use rth::{Kind, Result, Tensor};
use rth_vision::transforms::{
    InterpolationMode as Mode, PaddingMode, Size, Transform,
    presets::{
        ImageClassification, ObjectDetection, OpticalFlow, SemanticSegmentation,
        VideoClassification,
    },
    v2::{
        ElasticTransform, PadToShortEdge, RandomResize, RandomShortestSize, RandomZoomOut,
        ScaleJitter, UniformTemporalSubsample, functional as v2f,
    },
};

fn close(input: &Tensor, expected: &[f32]) -> Result<()> {
    let actual: Vec<f32> = input.f_reshape([-1])?.try_into()?;
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    Ok(())
}

#[test]
fn resized_sizes_and_padding_follow_v2_geometry() -> Result<()> {
    let input = Tensor::ones([2, 3, 4, 2], rth::kind::FLOAT_CPU);
    let mut rng = StdRng::seed_from_u64(9);
    let resized = RandomResize::new(4, 5).apply_with_rng(&input, &mut rng)?;
    assert_eq!(resized.size(), [2, 3, 8, 4]);
    let shortest = RandomShortestSize::new(vec![3], Some(5)).apply_with_rng(&input, &mut rng)?;
    assert_eq!(shortest.size(), [2, 3, 5, 2]);
    let jitter = ScaleJitter { scale_range: [1.0; 2], ..ScaleJitter::new([8, 6]) };
    assert_eq!(jitter.apply_with_rng(&input, &mut rng)?.size(), [2, 3, 6, 3]);
    let z = RandomZoomOut { side_range: [2.0; 2], p: 1.0, fill: 0.0 }
        .apply_with_rng(&input, &mut rng)?;
    assert_eq!(z.size(), [2, 3, 8, 4]);
    assert_eq!(z.sum(Kind::Float).double_value(&[]), 48.0);
    let pad = PadToShortEdge { size: 5, mode: PaddingMode::Constant(0.0) };
    assert_eq!(pad.apply(&input)?.size(), [2, 3, 5, 5]);
    assert_eq!(pad.apply(&DynamicImage::new_rgb8(2, 4))?.width(), 5);
    assert!(RandomResize::new(4, 4).apply(&input).is_err());
    Ok(())
}

#[test]
fn elastic_grid_and_video_sampling_match_torchvision() -> Result<()> {
    let input = Tensor::from_slice(&[1u8, 2, 3, 4, 5, 6]).view([1, 2, 3]);
    let offset = Tensor::from_slice(&[2.0f32 / 3.0, 0.0].repeat(6)).view([1, 2, 3, 2]);
    let warped = v2f::elastic(&input, &offset, Mode::Nearest, Some(&[127.0]))?;
    assert_eq!(Vec::<u8>::try_from(warped.reshape([-1]))?, [2, 3, 127, 5, 6, 127]);
    let transform = ElasticTransform {
        alpha: [0.0; 2],
        sigma: [0.0; 2],
        interpolation: Mode::Nearest,
        fill: None,
    };
    assert!(transform.apply(&input)?.equal(&input));
    assert!(v2f::elastic(&input, &offset.squeeze_dim(0), Mode::Nearest, None).is_err());

    let video = Tensor::arange(4, rth::kind::INT64_CPU).view([4, 1, 1, 1]);
    let transform = UniformTemporalSubsample { num_samples: 6 };
    assert_eq!(Vec::<i64>::try_from(transform.apply(&video)?.reshape([-1]))?, [0, 0, 1, 1, 2, 3]);
    let output = transform.apply(&video.unsqueeze(0).repeat([2, 1, 1, 1, 1]))?;
    assert_eq!(output.size(), [2, 6, 1, 1, 1]);
    assert_eq!(Vec::<i64>::try_from(output.reshape([-1]))?, [0, 0, 1, 1, 2, 3].repeat(2));
    assert!(v2f::uniform_temporal_subsample(&video, 0).is_err());
    Ok(())
}

#[test]
fn model_presets_match_torchvision_028_reference() -> Result<()> {
    let bytes = (0..36).map(|i| (i * 37 + 13) as u8).collect();
    let image = DynamicImage::ImageRgb8(RgbImage::from_raw(4, 3, bytes).unwrap());
    let classification =
        ImageClassification { resize_size: Size::short_edge(2), ..ImageClassification::new(2) };
    // torchvision.transforms._presets.ImageClassification on the same RGB input.
    close(
        &classification.apply(&image)?,
        &[
            -0.268_430_56,
            0.142_563_64,
            0.622_056_7,
            0.245_312_15,
            0.100_140_06,
            -0.285_013_97,
            0.222_689_2,
            0.625_350_24,
            0.252_200_5,
            0.583_355_3,
            0.356_775_67,
            0.304_488_1,
        ],
    )?;

    let rgb = Tensor::from_slice(&[0u8, 128, 255]).view([3, 1, 1]);
    close(&ObjectDetection.apply(&rgb)?, &[0.0, 128.0 / 255.0, 1.0])?;
    let (left, right) = OpticalFlow.apply(&(rgb.shallow_clone(), rgb.shallow_clone()))?;
    close(&left, &[-1.0, 256.0 / 255.0 - 1.0, 1.0])?;
    assert!(right.equal(&left));
    assert_eq!(SemanticSegmentation::new(None).apply(&rgb)?.size(), [3, 1, 1]);
    assert_eq!(
        SemanticSegmentation::new(Some(Size::short_edge(2))).apply(&image)?.size(),
        [3, 2, 2]
    );

    let values = [vec![0u8, 64, 128, 255].repeat(3), vec![255u8, 128, 64, 0].repeat(3)].concat();
    let input = Tensor::from_slice(&values).view([2, 3, 2, 2]);
    let video = VideoClassification::new([2; 2], Size::exact(2, 2)).apply(&input)?;
    assert_eq!(video.size(), [3, 2, 2, 2]);
    close(
        &video,
        &[
            -1.895_189_2,
            -0.794_542_8,
            0.306_103_7,
            2.490_198_6,
            2.490_198_6,
            0.306_103_7,
            -0.794_542_8,
            -1.895_189_2,
            -1.782_190_1,
            -0.648_839_83,
            0.484_510_4,
            2.733_502_1,
            2.733_502_1,
            0.484_510_4,
            -0.648_839_83,
            -1.782_190_1,
            -1.734_880_6,
            -0.578_230_2,
            0.578_420_16,
            2.873_648,
            2.873_648,
            0.578_420_16,
            -0.578_230_2,
            -1.734_880_6,
        ],
    )?;
    Ok(())
}

#[test]
fn iou_crop_keeps_instances_and_their_targets_together() -> Result<()> {
    use rth_vision::{
        transforms::v2::RandomIoUCrop,
        tv_tensors::{BoundingBoxes, BoxFormat, Image, KeyPoints, Mask, Sample},
    };

    let image = Tensor::ones([3, 4, 4], rth::kind::FLOAT_CPU);
    let boxes = Tensor::from_slice(&[0.0f32, 0., 2., 2., 2., 2., 4., 4.]).view([2, 4]);
    let masks = Tensor::from_slice(&[vec![7u8; 16], vec![9u8; 16]].concat()).view([2, 4, 4]);
    let points = Tensor::from_slice(&[1.0f32, 1., 3., 3.]).view([2, 1, 2]);
    let input = Sample::new(Image::new(image)?)
        .with_boxes(BoundingBoxes::new(boxes, BoxFormat::Xyxy, [4, 4])?)?
        .with_masks(Mask::new(masks)?)?
        .with_keypoints(KeyPoints::new(points, [4, 4])?)?
        .with_labels(Tensor::from_slice(&[7i64, 9]))?;
    let crop = RandomIoUCrop { scale: [0.5; 2], sampler_options: vec![0.9], ..Default::default() };
    let output = crop.apply_with_rng(&input, &mut StdRng::seed_from_u64(42))?;
    assert_eq!(output.canvas_size(), [2, 2]);
    assert_eq!(output.boxes().unwrap().tensor().size(), [1, 4]);
    assert_eq!(Vec::<i64>::try_from(output.labels().unwrap())?, [7]);
    assert_eq!(Vec::<u8>::try_from(output.masks().unwrap().tensor().reshape([-1]))?, [7; 4]);
    assert_eq!(Vec::<f32>::try_from(output.keypoints().unwrap().tensor().reshape([-1]))?, [1., 1.]);
    assert_eq!(input.labels().unwrap().size(), [2]);
    Ok(())
}

#[test]
fn v2_random_resized_crop_uses_v2_interpolation() -> Result<()> {
    use rth_vision::transforms::{functional::pil_to_tensor, v2::RandomResizedCrop};
    let image = DynamicImage::ImageRgb8(
        RgbImage::from_raw(4, 3, (0..36).map(|i| (i * 37 + 13) as u8).collect()).unwrap(),
    );
    let input = pil_to_tensor(&image)?;
    let crop = RandomResizedCrop {
        scale: [1.0; 2],
        ratio: [4.0 / 3.0; 2],
        ..RandomResizedCrop::new(2, 3)
    };
    let output = crop.apply(&input)?;
    assert!(output.equal(&v2f::resize(&input, Size::exact(2, 3), Mode::Bilinear, true)?));
    assert!(output.equal(&v2f::resized_crop(
        &input,
        0,
        0,
        3,
        4,
        Size::exact(2, 3),
        Mode::Bilinear,
        true
    )?));
    Ok(())
}

#[test]
fn structured_sanitizers_keep_their_categories_and_associated_rows() -> Result<()> {
    use rth_vision::{
        transforms::v2::{SanitizeBoundingBoxes, SanitizeKeyPoints},
        tv_tensors::{BoundingBoxes, BoxFormat, Image, KeyPoints, Sample},
    };

    let image = Tensor::ones([3, 4, 4], rth::kind::FLOAT_CPU);
    let coords = Tensor::from_slice(&[1.0f32, 1., 1., 2., 2., 2., 4., 4.]).view([2, 4]);
    let points = Tensor::from_slice(&[1.0f32, 1., 6., 6.]).view([2, 1, 2]);
    let sample = Sample::new(Image::new(image)?)
        .with_boxes(BoundingBoxes::new(coords, BoxFormat::Xyxy, [4, 4])?)?
        .with_keypoints(KeyPoints::new(points, [4, 4])?)?
        .with_labels(Tensor::from_slice(&[7i64, 9]))?;
    let by_boxes = SanitizeBoundingBoxes::default().apply(&sample)?;
    assert_eq!(Vec::<i64>::try_from(by_boxes.labels().unwrap())?, [9]);
    assert_eq!(by_boxes.keypoints().unwrap().tensor().size(), [1, 1, 2]);
    let by_points = SanitizeKeyPoints.apply(&sample)?;
    assert_eq!(Vec::<i64>::try_from(by_points.labels().unwrap())?, [7]);
    assert_eq!(by_points.boxes().unwrap().tensor().size(), [1, 4]);
    Ok(())
}
