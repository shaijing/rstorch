use std::io::Cursor;

use ::image::ImageOutputFormat;
use rth::{Cuda, Device, Kind, Result, Tensor};
use rth_vision::{
    io::image,
    utils::{
        draw_bounding_boxes, draw_keypoints, draw_segmentation_masks, flow_to_image, make_grid,
        save_image, write_image, BoundingBoxOptions, GridOptions, KeypointOptions, LabelFont,
        Palette,
    },
};

fn bytes(input: &Tensor) -> Result<Vec<u8>> {
    input.f_to_device(Device::Cpu)?.f_reshape([-1])?.try_into()
}

fn devices() -> impl Iterator<Item = Device> {
    [Some(Device::Cpu), Cuda::is_available().then_some(Device::Cuda(0))].into_iter().flatten()
}

#[test]
fn grid_matches_torchvision_padding_and_preserves_gradients() -> Result<()> {
    let expected = [
        99, 99, 99, 99, 99, 99, 99, 99, 0, 1, 99, 4, 5, 99, 99, 2, 3, 99, 6, 7, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 8, 9, 99, 99, 99, 99, 99, 10, 11, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99,
    ];
    let options = GridOptions { nrow: 2, padding: 1, pad_value: 99.0, ..Default::default() };
    for device in devices() {
        let input = Tensor::arange(12, (Kind::Uint8, device)).view([3, 1, 2, 2]);
        let grid = make_grid(&input, options)?;
        assert_eq!(bytes(&grid)?, expected.repeat(3));
        assert_eq!(grid.size(), [3, 7, 7]);
        assert_eq!(grid.device(), device);
        let input = input.to_kind(Kind::Float).transpose(2, 3).set_requires_grad(true);
        assert!(!input.is_contiguous());
        let grid = make_grid(&input, options)?;
        grid.sum(None).backward();
        assert_eq!(
            Vec::<f32>::try_from(input.grad().to_device(Device::Cpu).reshape([-1]))?,
            [3.0; 12]
        );
    }
    Ok(())
}

#[test]
fn grid_normalizes_per_image_and_encodes_batched_png() -> Result<()> {
    let a = Tensor::from_slice(&[5.0f32, 5.0, 5.0, 7.0]).view([1, 2, 2]);
    let b = Tensor::from_slice(&[11.0f32, 17.0, 11.0, 17.0]).view([1, 2, 2]);
    let images = [a, b];
    let options = GridOptions {
        nrow: 2,
        normalize: true,
        scale_each: true,
        padding: 0,
        ..Default::default()
    };
    let mut output = Cursor::new(Vec::new());
    write_image(&images, &mut output, ImageOutputFormat::Png, options)?;
    let grid = image::load_from_memory(output.get_ref())?;
    assert_eq!(grid.size(), [3, 2, 4]);
    assert_eq!(bytes(&grid)?, [0, 0, 0, 255, 0, 255, 0, 255].repeat(3));

    let path = tempfile::tempdir()?;
    let file = path.path().join("single.png");
    let image = Tensor::from_slice(&[0.0f32, 0.5, 1.0]).view([1, 3]);
    save_image(&image, &file, GridOptions::default())?;
    assert_eq!(bytes(&image::load(&file)?)?, [0, 128, 255].repeat(3));
    assert!(make_grid(&image, GridOptions { nrow: 0, ..Default::default() }).is_err());
    Ok(())
}

#[test]
fn boxes_and_visibility_match_torchvision_on_cpu_and_cuda() -> Result<()> {
    let expected_box = [
        30, 30, 30, 30, 30, 30, 30, 200, 200, 200, 200, 30, 30, 200, 97, 97, 200, 30, 30, 200, 200,
        200, 200, 30, 30, 30, 30, 30, 30, 30,
    ];
    let expected_keypoints = [
        30, 100, 30, 30, 100, 30, 100, 255, 255, 255, 255, 100, 30, 100, 30, 100, 100, 30, 100,
        255, 255, 255, 100, 30, 30, 100, 30, 100, 30, 30,
    ];
    for device in devices() {
        let image = Tensor::full([3, 5, 6], 30, (Kind::Uint8, device));
        let boxes = Tensor::from_slice(&[1.0f32, 1.0, 4.0, 3.0]).view([1, 4]);
        let options = BoundingBoxOptions {
            colors: Palette::Color([200, 40, 70]),
            fill: true,
            ..Default::default()
        };
        let drawn = draw_bounding_boxes(&image, &boxes, options)?;
        assert_eq!(drawn.device(), device);
        assert_eq!(bytes(&drawn.get(0))?, expected_box);
        assert_eq!(bytes(&image)?, [30; 90]);

        let points = Tensor::from_slice(&[1.0f32, 1., 4., 1., 5., 3., 1., 3., 3., 3., 0., 0.])
            .view([2, 3, 2]);
        let visible = Tensor::from_slice(&[true, true, false, true, true, false]).view([2, 3, 1]);
        let options = KeypointOptions {
            radius: 1,
            width: 1,
            color: [100, 150, 200],
            connectivity: &[(0, 1), (1, 2)],
            visibility: Some(&visible),
            ..Default::default()
        };
        let drawn = draw_keypoints(&image, &points, options)?;
        assert_eq!(bytes(&drawn.get(0))?, expected_keypoints);
        assert_eq!(drawn.device(), device);
    }
    Ok(())
}

#[test]
fn default_keypoint_radius_and_oriented_box_geometry_are_rasterized() -> Result<()> {
    let image = Tensor::zeros([3, 5, 5], (Kind::Uint8, Device::Cpu));
    let point = Tensor::from_slice(&[2.0f32, 2.0]).view([1, 1, 2]);
    let drawn = draw_keypoints(&image, &point, KeypointOptions::default())?;
    assert_eq!(
        Vec::<i64>::try_from(drawn.get(0).gt(0).sum_dim_intlist(
            [1i64].as_slice(),
            false,
            Kind::Int64
        ))?,
        [3, 5, 5, 5, 3]
    );

    let image = Tensor::zeros([1, 20, 20], (Kind::Uint8, Device::Cpu));
    let box_ = Tensor::from_slice(&[1i64, 1, 17, 1, 17, 17, 1, 17]).view([1, 8]);
    let options = BoundingBoxOptions { colors: Palette::Color([255, 0, 0]), ..Default::default() };
    let drawn = draw_bounding_boxes(&image, &box_, options)?;
    assert_eq!(drawn.size(), [3, 20, 20]);
    assert_eq!(drawn.int64_value(&[0, 1, 5]), 255);
    assert_eq!(drawn.int64_value(&[0, 1, 8]), 0);
    assert_eq!(drawn.int64_value(&[0, 1, 12]), 255);

    let options = BoundingBoxOptions {
        labels: Some(&["A"]),
        colors: Palette::Color([200, 50, 50]),
        label_background: Some(Palette::Color([255; 3])),
        font: LabelFont::Bitmap { scale: 1 },
        ..Default::default()
    };
    let label_box = Tensor::from_slice(&[1i64, 1, 17, 17]).view([1, 4]);
    let drawn = draw_bounding_boxes(&image, &label_box, options)?;
    assert_eq!(drawn.int64_value(&[1, 2, 2]), 255);
    assert_eq!(drawn.int64_value(&[1, 3, 5]), 0);
    Ok(())
}

#[test]
fn masks_and_flow_match_torchvision_bytes() -> Result<()> {
    for device in devices() {
        let image = Tensor::full([3, 1, 4], 30, (Kind::Uint8, device));
        let masks = Tensor::from_slice(&[true, true, false, false, false, true, true, false])
            .view([2, 1, 4]);
        let result = draw_segmentation_masks(
            &image,
            &masks,
            0.5,
            Palette::Colors(&[[100, 200, 50], [0, 20, 180]]),
        )?;
        assert_eq!(bytes(&result)?, [65, 15, 15, 30, 115, 15, 25, 30, 40, 15, 105, 30]);

        let flow = Tensor::from_slice(&[0.0f32, 1., -1., 0., 0., 0., 0., 1.])
            .view([2, 1, 4])
            .to_device(device);
        let painted = flow_to_image(&flow)?;
        assert_eq!(painted.device(), device);
        assert_eq!(painted.size(), [3, 1, 4]);
        assert_eq!(bytes(&painted)?, [255, 255, 0, 255, 255, 0, 209, 229, 255, 0, 255, 0]);
        let batch = Tensor::stack(&[&flow, &(&flow * 2.0)], 0);
        let painted = flow_to_image(&batch)?;
        assert_eq!(painted.size(), [2, 3, 1, 4]);
        assert!(!painted.get(0).equal(&painted.get(1)));
        assert!(flow_to_image(&flow.to_kind(Kind::Double)).is_err());
    }
    Ok(())
}
