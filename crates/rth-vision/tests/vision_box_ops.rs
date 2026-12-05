use rth::{Device, Kind, Reduction, Result, Tensor};
use rth_vision::ops::{
    BoxFormat, batched_nms, box_area, box_area_with_format, box_convert, box_iou,
    box_iou_with_format, clip_boxes_to_image, complete_box_iou, complete_box_iou_loss,
    distance_box_iou, distance_box_iou_loss, generalized_box_iou, generalized_box_iou_loss, nms,
    remove_small_boxes,
};

fn close(tensor: &Tensor, reference: &[f64], tol: f64) -> Result<()> {
    let values = Vec::<f64>::try_from(
        tensor.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?,
    )?;
    assert_eq!(values.len(), reference.len());
    for (actual, expected) in values.iter().zip(reference) {
        assert!((actual - expected).abs() <= tol, "actual {actual}, expected {expected}");
    }
    Ok(())
}

fn devices() -> impl Iterator<Item = Device> {
    [Device::Cpu].into_iter().chain(rth::Cuda::is_available().then_some(Device::Cuda(0)))
}

#[test]
fn metrics_match_torchvision_on_transposed_and_batched_boxes() -> Result<()> {
    for device in devices() {
        let a = Tensor::from_slice(&[0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 2.0, 4.0, 1.0, 2.0, 3.0, 4.0])
            .f_to_device(device)?
            .view([4, 3])
            .transpose(0, 1);
        let b = Tensor::from_slice(&[1.0, 0.0, 3.0, 3.0, 1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 3.0, 3.0])
            .f_to_device(device)?
            .view([3, 4]);
        assert!(!a.is_contiguous());
        close(&box_area(&a)?, &[4.0, 2.0, 4.0], 1e-12)?;
        close(&box_iou(&a, &b)?, &[0.25, 0.0, 0.0, 1.0 / 7.0, 0.2, 0.5, 0.0, 0.0, 0.0], 1e-10)?;
        close(
            &generalized_box_iou(&a, &b)?,
            &[
                0.138888888888889,
                -0.333333333333333,
                -0.444444444444444,
                -0.079365079365079,
                0.033333333333333,
                0.5,
                -0.166666666666667,
                -0.333333333333333,
                -0.583333333333333,
            ],
            1e-10,
        )?;
        close(
            &distance_box_iou(&a, &b, 1e-7)?,
            &[
                0.180555555941358,
                -0.1999999992,
                -0.249999998611111,
                0.031746032363316,
                0.103846154585799,
                0.450000001,
                -0.0999999996,
                -0.12999999948,
                -0.16999999932,
            ],
            1e-10,
        )?;
        close(
            &complete_box_iou(&a, &b, 1e-7)?,
            &[
                0.180229899875296,
                -0.1999999992,
                -0.249999998611111,
                0.019399800352822,
                0.101755376104308,
                0.446751872300777,
                -0.102170631627993,
                -0.142527402272547,
                -0.182527402112547,
            ],
            1e-10,
        )?;
        let a_xywh = box_convert(&a, BoxFormat::Xyxy, BoxFormat::Xywh)?;
        let b_xywh = box_convert(&b, BoxFormat::Xyxy, BoxFormat::Xywh)?;
        close(&box_area_with_format(&a_xywh, BoxFormat::Xywh)?, &[4.0, 2.0, 4.0], 1e-12)?;
        let batch = box_iou_with_format(
            &a_xywh.unsqueeze(0).expand([2, 3, 4], true),
            &b_xywh,
            BoxFormat::Xywh,
        )?;
        assert_eq!(batch.size(), [2, 3, 3]);
        assert_eq!(batch.device(), device);
        let blank = Tensor::zeros([2, 0, 4], (Kind::Half, device));
        let paired = box_iou(&blank, &b.to_kind(Kind::Half))?;
        assert_eq!(paired.kind(), Kind::Float);
        assert_eq!(paired.size(), [2, 0, 3]);
    }
    Ok(())
}

#[test]
fn aligned_iou_losses_match_torchvision_gradients_and_empty_reduction() -> Result<()> {
    for device in devices() {
        let a = Tensor::from_slice(&[0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 4.0, 3.0, 0.0, 0.0, 1.0, 4.0])
            .f_to_device(device)?
            .view([3, 4])
            .set_requires_grad(true);
        let b = Tensor::from_slice(&[1.0, 0.0, 3.0, 3.0, 1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 3.0, 3.0])
            .f_to_device(device)?
            .view([3, 4]);
        close(
            &generalized_box_iou_loss(&a, &b, Reduction::None, 1e-7)?,
            &[0.861111113001543, 0.966666667888889, 1.583333328472222],
            1e-10,
        )?;
        close(
            &distance_box_iou_loss(&a, &b, Reduction::None, 1e-7)?,
            &[0.819444447183642, 0.896153849414201, 1.16999999932],
            1e-10,
        )?;
        let loss = complete_box_iou_loss(&a, &b, Reduction::None, 1e-7)?;
        close(&loss, &[0.819770103248375, 0.898244627885759, 1.182527402112547], 1e-10)?;
        loss.sum(Kind::Double).backward();
        close(
            &a.grad(),
            &[
                -0.095732287733518,
                0.000246178652693,
                -0.304730670181862,
                -0.122352658782258,
                0.274323818414950,
                0.021529869247843,
                0.075143631105669,
                -0.203660043598503,
                -0.028291347801934,
                0.031672836593683,
                -0.090908651884466,
                -0.071672836433684,
            ],
            1e-10,
        )?;

        let empty = Tensor::zeros([0, 4], (Kind::Float, device)).set_requires_grad(true);
        let zero = distance_box_iou_loss(&empty, &empty.detach(), Reduction::Mean, 1e-7)?;
        close(&zero, &[0.0], 0.0)?;
        zero.backward();
        assert_eq!(empty.grad().size(), [0, 4]);
    }
    Ok(())
}

#[test]
fn rotated_formats_and_intersection_match_torchvision() -> Result<()> {
    for device in devices() {
        let a = Tensor::from_slice(&[2.0, 2.0, 3.0, 2.0, 30.0, 1.0, 1.0, 2.0, 1.0, 45.0])
            .f_to_device(device)?
            .view([2, 5]);
        let b = Tensor::from_slice(&[2.0, 2.0, 3.0, 2.0, 10.0, 1.0, 2.0, 2.0, 3.0, -10.0])
            .f_to_device(device)?
            .view([2, 5]);
        let expected = [0.755768358707428, 0.338749885559082, 0.080675214529037, 0.250541090965271];
        for format in [BoxFormat::Cxcywhr, BoxFormat::Xywhr, BoxFormat::Xyxyxyxy] {
            let b1 = box_convert(&a, BoxFormat::Cxcywhr, format)?;
            let b2 = box_convert(&b, BoxFormat::Cxcywhr, format)?;
            let overlap = box_iou_with_format(&b1, &b2, format)?;
            assert_eq!(overlap.device(), device);
            close(&overlap, &expected, 2e-7)?;
        }
        let empty = Tensor::zeros([0, 5], (Kind::Double, device));
        assert_eq!(box_iou_with_format(&empty, &b, BoxFormat::Cxcywhr)?.size(), [0, 2]);
        let integer = Tensor::from_slice(&[2i64, 2, 3, 2, 30]);
        let result = box_convert(&integer, BoxFormat::Cxcywhr, BoxFormat::Xywhr)?;
        assert_eq!(result.kind(), Kind::Int64);
        assert_eq!(Vec::<i64>::try_from(result)?, [0, 2, 3, 2, 30]);
    }
    Ok(())
}

#[test]
fn nms_and_clipping_use_expected_indices_and_thresholds() -> Result<()> {
    for device in devices() {
        let boxes =
            Tensor::from_slice(&[0f32, 0., 2., 2., 0., 0., 2., 2., 1., 1., 4., 4., 0., 0., 2., 2.])
                .f_to_device(device)?
                .view([4, 4]);
        let scores = Tensor::from_slice(&[0.9f32, 0.9, 0.7, 0.8]).f_to_device(device)?;
        let cats = Tensor::from_slice(&[1i64, 1, 0, 0]).f_to_device(device)?;
        assert_eq!(
            Vec::<i64>::try_from(nms(&boxes, &scores, 0.5)?.f_to_device(Device::Cpu)?)?,
            [0, 2]
        );
        assert_eq!(
            Vec::<i64>::try_from(
                batched_nms(&boxes, &scores, &cats, 0.5)?.f_to_device(Device::Cpu)?
            )?,
            [0, 3, 2]
        );
        assert_eq!(nms(&boxes, &scores, 1.0)?.size(), [4]);

        let source = Tensor::from_slice(&[-1f32, -2., 7., 4., 0., 1., 1., 3.])
            .f_to_device(device)?
            .view([2, 4]);
        let clipped = clip_boxes_to_image(&source, [3, 5])?;
        close(&clipped, &[0.0, 0.0, 5.0, 3.0, 0.0, 1.0, 1.0, 3.0], 0.0)?;
        assert_eq!(
            Vec::<i64>::try_from(remove_small_boxes(&clipped, 2.0)?.f_to_device(Device::Cpu)?)?,
            [0]
        );
        let empty = nms(&boxes.narrow(0, 0, 0), &scores.narrow(0, 0, 0), 0.5)?;
        assert_eq!(empty.kind(), Kind::Int64);
        assert_eq!(empty.device(), device);
        assert_eq!(empty.size(), [0]);
    }
    Ok(())
}
