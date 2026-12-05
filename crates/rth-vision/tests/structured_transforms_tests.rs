use rth::{Device, Kind, Result, Tensor};
use rth_vision::{
    datasets::{
        annotated::CocoObject,
        data::{DataLoader, DatasetExt, collate_vec},
    },
    transforms::v2::structured::coco_sample,
    transforms::{InterpolationMode, PaddingMode, Size, functional::Affine},
    tv_tensors::{BoundingBoxes, BoxFormat, ClampingMode, Image, KeyPoints, Mask, Sample},
};

#[test]
fn joint_crop_resize_and_pad_match_torchvision_coordinates() -> Result<()> {
    let image =
        Image::new(Tensor::f_arange(24, (Kind::Uint8, Device::Cpu))?.f_reshape([1, 4, 6])?)?;
    let sample = Sample::new(image)
        .with_boxes(BoundingBoxes::new(
            Tensor::f_from_slice(&[1.0f32, 1.0, 4.0, 3.0, 0.0, 0.0, 1.0, 1.0])?
                .f_reshape([2, 4])?,
            BoxFormat::Xyxy,
            [4, 6],
        )?)?
        .with_keypoints(KeyPoints::new(
            Tensor::f_from_slice(&[2.0f32, 1.0, 3.0, 2.0, 0.0, 0.0, 1.0, 1.0])?
                .f_reshape([2, 2, 2])?,
            [4, 6],
        )?)?
        .with_masks(Mask::new(
            Tensor::f_arange(48, (Kind::Int64, Device::Cpu))?.f_reshape([2, 4, 6])?,
        )?)?
        .with_labels(Tensor::f_from_slice(&[5i64, 8])?)?;
    let result = sample
        .horizontal_flip()?
        .resize(Size::exact(8, 12), InterpolationMode::Nearest, false)?
        .crop(1, 2, 6, 8)?
        .pad([1, 2, 3, 0], PaddingMode::Constant(0.0))?;
    assert_eq!(result.canvas_size(), [8, 12]);

    // References generated with local torchvision 0.28 transforms.v2.
    assert_eq!(
        Vec::<f32>::try_from(result.boxes().unwrap().tensor().f_reshape([-1])?)?,
        [3.0, 3.0, 9.0, 7.0, 9.0, 2.0, 9.0, 3.0],
    );
    assert_eq!(
        Vec::<f32>::try_from(result.keypoints().unwrap().tensor().f_reshape([-1])?)?,
        [5.0, 3.0, 3.0, 5.0, 9.0, 1.0, 7.0, 3.0],
    );
    let mask = result.masks().unwrap().tensor();
    let row = mask.f_get(0)?.f_get(2)?;
    assert_eq!(Vec::<i64>::try_from(row)?, [0, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0, 0]);
    assert_eq!(mask.f_get(1)?.f_get(7)?.int64_value(&[8]), 43);
    let sanitized = result.sanitize(1.0, 1.0)?;
    assert_eq!(Vec::<i64>::try_from(sanitized.labels().unwrap())?, [5]);
    assert_eq!(sanitized.masks().unwrap().tensor().size(), [1, 8, 12]);
    assert_eq!(sanitized.keypoints().unwrap().tensor().size(), [1, 2, 2]);
    assert_eq!(Vec::<i64>::try_from(sample.labels().unwrap())?, [5, 8]);
    Ok(())
}

#[test]
fn joint_affine_and_perspective_move_image_mask_and_landmarks() -> Result<()> {
    let mut pixels = [0u8; 25];
    pixels[6] = 1;
    let image = Tensor::f_from_slice(&pixels)?.f_reshape([1, 5, 5])?;
    let sample = Sample::new(Image::new(image.shallow_clone())?)
        .with_boxes(BoundingBoxes::new(
            Tensor::f_from_slice(&[1., 1., 2., 2.])?,
            BoxFormat::Xyxy,
            [5, 5],
        )?)?
        .with_keypoints(KeyPoints::new(
            Tensor::f_from_slice(&[1., 1.])?.f_reshape([1, 2])?,
            [5, 5],
        )?)?
        .with_semantic_mask(Mask::new(image.f_get(0)?)?)?;
    let expected = [2., 1., 3., 2.];
    let affine = sample.affine(
        Affine { translate: [1.0, 0.0], ..Affine::default() },
        InterpolationMode::Nearest,
        None,
    )?;
    let perspective = sample.perspective(
        [[0., 0.], [4., 0.], [4., 4.], [0., 4.]],
        [[1., 0.], [5., 0.], [5., 4.], [1., 4.]],
        InterpolationMode::Nearest,
        None,
    )?;
    let displacement = Tensor::f_from_slice(&[-0.4f64, 0.0])?
        .f_reshape([1, 1, 1, 2])?
        .f_expand([1, 5, 5, 2], false)?;
    let elastic = sample.elastic_transform(&displacement, InterpolationMode::Nearest, None)?;
    for transformed in [affine, perspective, elastic] {
        assert_eq!(transformed.image().tensor().int64_value(&[0, 1, 2]), 1);
        assert_eq!(transformed.semantic_mask().unwrap().tensor().int64_value(&[1, 2]), 1);
        let boxes = Vec::<f64>::try_from(transformed.boxes().unwrap().tensor().f_reshape([-1])?)?;
        assert!(boxes.iter().zip(expected).all(|(&a, b)| (a - b).abs() < 1e-5));
        let points =
            Vec::<f64>::try_from(transformed.keypoints().unwrap().tensor().f_reshape([-1])?)?;
        assert!(points.iter().zip([2., 1.]).all(|(&a, b)| (a - b).abs() < 1e-5));
    }
    Ok(())
}

#[test]
fn rotated_conversion_roundtrips_and_hard_clamp_keeps_corners_inside() -> Result<()> {
    let boxes = BoundingBoxes::new(
        Tensor::f_from_slice(&[1.0f64, 2.0, 3.0, 2.0, 30.0])?,
        BoxFormat::Cxcywhr,
        [5, 6],
    )?;
    let corners = boxes.convert(BoxFormat::Xyxyxyxy)?;
    let roundtrip = corners.convert(BoxFormat::Cxcywhr)?;
    let values = Vec::<f64>::try_from(roundtrip.tensor().f_reshape([-1])?)?;
    assert!(
        values
            .iter()
            .zip([1.0, 2.0, 3.0, 2.0, 30.0])
            .all(|(&actual, expected)| (actual - expected).abs() < 1e-9)
    );
    let hard =
        boxes.with_clamping_mode(ClampingMode::Hard).clamp()?.convert(BoxFormat::Xyxyxyxy)?;
    let values = Vec::<f64>::try_from(hard.tensor().f_reshape([-1])?)?;
    for point in values.chunks_exact(2) {
        assert!((-1e-9..=6.0 + 1e-9).contains(&point[0]));
        assert!((-1e-9..=5.0 + 1e-9).contains(&point[1]));
    }
    Ok(())
}

#[test]
fn coco_dataset_adapter_works_in_parallel_and_decodes_masks() -> Result<()> {
    let annotations: Vec<CocoObject> = serde_json::from_value(serde_json::json!([
        {
            "id": 1, "image_id": 1, "category_id": 7, "bbox": [0, 0, 2, 2], "area": 4,
            "keypoints": [0, 0, 2], "segmentation": {"size": [2, 2], "counts": "121"}
        }
    ]))
    .unwrap();
    let dataset = vec![annotations].map(|annotations| {
        coco_sample((Tensor::f_zeros([3, 2, 2], (Kind::Uint8, Device::Cpu))?, annotations))
    });
    let loader = DataLoader::new(dataset, 1, collate_vec)?.num_workers(1);
    let mut iter = loader.iter()?;
    let batch = iter.next().unwrap()?;
    let sample = &batch.as_slice()[0];
    assert_eq!(Vec::<i64>::try_from(sample.labels().unwrap())?, [7]);
    assert_eq!(
        Vec::<u8>::try_from(sample.masks().unwrap().tensor().f_reshape([-1])?)?,
        [0, 1, 1, 0]
    );
    assert_eq!(Vec::<f64>::try_from(sample.visibility().unwrap().f_reshape([-1])?)?, [2.0]);
    assert!(iter.next().is_none());
    Ok(())
}

#[test]
fn anisotropic_resize_refits_rotated_boxes_like_torchvision() -> Result<()> {
    let image = Image::new(Tensor::f_zeros([3, 8, 8], (Kind::Uint8, Device::Cpu))?)?;
    let box_ = BoundingBoxes::new(
        Tensor::f_from_slice(&[3.0f64, 4.0, 2.0, 3.0, 30.0])?,
        BoxFormat::Cxcywhr,
        [8, 8],
    )?
    .with_clamping_mode(ClampingMode::None);
    let output = Sample::new(image).with_boxes(box_)?.resize(
        Size::exact(8, 16),
        InterpolationMode::Nearest,
        false,
    )?;
    let values = Vec::<f64>::try_from(output.boxes().unwrap().tensor().f_reshape([-1])?)?;
    let expected = [6.0, 4.0, 3.0237155, 5.9325876, 49.1066017];
    assert!(values.iter().zip(expected).all(|(&a, b)| (a - b).abs() < 2e-5), "{values:?}");
    Ok(())
}

#[test]
fn semantic_adapters_keep_id_values_and_reject_missing_targets() -> Result<()> {
    use rth_vision::datasets::{annotated::CityscapesTarget, classification::PetAnnotationValue};
    use rth_vision::transforms::v2::structured::{
        cityscapes_instance_sample, cityscapes_semantic_sample, oxford_trimap_sample,
    };

    let image = Tensor::f_zeros([3, 1, 2], (Kind::Uint8, Device::Cpu))?;
    let ids = Tensor::f_from_slice(&[26001i64, 24002])?.f_reshape([1, 2])?;
    let result =
        cityscapes_instance_sample((image.shallow_clone(), vec![CityscapesTarget::Instance(ids)]))?
            .horizontal_flip()?;
    assert_eq!(
        Vec::<i64>::try_from(result.semantic_mask().unwrap().tensor().f_reshape([-1])?)?,
        [24002, 26001],
    );
    assert!(cityscapes_semantic_sample((image.shallow_clone(), Vec::new())).is_err());
    let trimap = Tensor::f_from_slice(&[1u8, 3])?.f_reshape([1, 2])?;
    let result = oxford_trimap_sample((image, vec![PetAnnotationValue::Segmentation(trimap)]))?
        .pad_with_mask_fill([1, 0, 0, 0], PaddingMode::Constant(0.0), 2.0)?;
    assert_eq!(
        Vec::<u8>::try_from(result.semantic_mask().unwrap().tensor().f_reshape([-1])?)?,
        [2, 1, 3],
    );
    Ok(())
}
