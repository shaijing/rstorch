use std::convert::Infallible;

use rand::{SeedableRng, TryRng, rngs::StdRng};
use rth::{Device, Kind, Result, Tensor};
use rth_vision::{
    datasets::data::DataLoader,
    transforms::{
        InterpolationMode, Transform,
        v2::{
            AugMix, AutoAugment, CutMix, GaussianNoise, Jpeg, LinearTransformation, MixUp,
            RandAugment, RandomChoice, RandomInvert, RandomOrder, RandomPhotometricDistort,
            TrivialAugmentWide,
        },
    },
};

struct ZeroRng;

impl TryRng for ZeroRng {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> std::result::Result<u32, Self::Error> {
        Ok(0)
    }

    fn try_next_u64(&mut self) -> std::result::Result<u64, Self::Error> {
        Ok(0)
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> std::result::Result<(), Self::Error> {
        dest.fill(0);
        Ok(())
    }
}

fn pixels(input: Tensor) -> Result<Vec<u8>> {
    input.view([-1]).try_into()
}

fn close(output: Tensor, expected: &[f32]) -> Result<()> {
    let values: Vec<f32> = output.reshape([-1]).try_into()?;
    assert_eq!(values.len(), expected.len());
    for (a, b) in values.iter().zip(expected) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }
    Ok(())
}

#[test]
fn mixup_and_cutmix_transform_image_and_labels_like_torchvision() -> Result<()> {
    let data = Tensor::from_slice(&[1f32, 2., 3., 4., 11., 12., 13., 14.]).view([2, 1, 2, 2]);
    let labels = Tensor::from_slice(&[0i64, 1]);
    let (out, probs) = MixUp::new(2).apply_with_weight(&data, &labels, 0.75)?;
    close(out, &[3.5, 4.5, 5.5, 6.5, 8.5, 9.5, 10.5, 11.5])?;
    close(probs, &[0.75, 0.25, 0.25, 0.75])?;
    let (out, probs) = CutMix::new(2).apply_with_box(&data, &labels, [0, 0, 1, 2])?;
    close(out, &[11., 2., 13., 4., 1., 12., 3., 14.])?;
    close(probs, &[0.5; 4])?;
    close(data, &[1., 2., 3., 4., 11., 12., 13., 14.])?;
    Ok(())
}

#[test]
fn batch_mixing_validates_and_integrates_with_dataloader() -> Result<()> {
    let loader = DataLoader::new(vec![0i64, 1], 2, |samples| {
        let pairs = samples
            .into_iter()
            .map(|i| (Tensor::full([1, 2, 2], i, (Kind::Float, Device::Cpu)), Tensor::from(i)))
            .collect();
        MixUp::new(2).collate(pairs)
    })?;
    let (out, probs) = loader.iter()?.next().unwrap()?;
    assert_eq!(out.size(), [2, 1, 2, 2]);
    close(probs.sum_dim_intlist([-1].as_slice(), false, Kind::Float), &[1., 1.])?;
    let image = Tensor::zeros([2, 1, 2, 2], (Kind::Uint8, Device::Cpu));
    let labels = Tensor::from_slice(&[0i64, 1]);
    assert!(MixUp::new(1).apply_with_weight(&image, &labels, 0.5).is_err());
    assert!(CutMix::new(2).apply_with_box(&image, &labels, [-1, 0, 1, 1]).is_err());
    assert!(MixUp::new(2).apply_with_weight(&image, &labels, f64::NAN).is_err());
    let empty = CutMix::new(2).apply_with_box(&image, &labels, [0, 0, 0, 0])?;
    close(empty.1, &[1., 0., 0., 1.])?;
    Ok(())
}

#[test]
fn imagenet_autoaugment_first_subpolicy_matches_torchvision() -> Result<()> {
    let image = Tensor::from_slice(&[
        0u8, 42, 99, 155, 240, 22, 71, 115, 164, 199, 28, 83, 137, 183, 204, 34, 95, 147, 196, 225,
        39, 106, 150, 192, 254,
    ])
    .view([1, 5, 5]);
    let expected = [
        0, 16, 32, 96, 0, 16, 80, 112, 112, 144, 32, 80, 128, 176, 192, 96, 144, 144, 176, 192, 0,
        144, 192, 224, 0,
    ];
    let result = AutoAugment::default().apply_with_rng(&image, &mut ZeroRng)?;
    assert_eq!(pixels(result)?, expected);
    let decoded = rth_vision::transforms::functional::to_pil_image(&image, None)?;
    let result = AutoAugment::default().apply_with_rng(&decoded, &mut ZeroRng)?;
    // The Pillow reference uses a different nearest-neighbor tie at (3, 2).
    let mut expected_pillow = expected;
    expected_pillow[17] = 192;
    assert_eq!(result.as_bytes(), expected_pillow);
    Ok(())
}

#[test]
fn policy_sampling_is_seeded_and_rejects_invalid_parameters() -> Result<()> {
    let image =
        Tensor::arange(300, (Kind::Int64, Device::Cpu)).to_kind(Kind::Uint8).view([3, 10, 10]);
    let augmentations: Vec<Box<dyn Transform>> = vec![
        Box::new(AutoAugment::default()),
        Box::new(RandAugment::default()),
        Box::new(TrivialAugmentWide::default()),
        Box::new(AugMix {
            mixture_width: 2,
            chain_depth: 2,
            interpolation: InterpolationMode::Nearest,
            ..Default::default()
        }),
    ];
    for augmentation in augmentations {
        let output = augmentation.apply_with_rng(&image, &mut StdRng::seed_from_u64(11))?;
        let repeated = augmentation.apply_with_rng(&image, &mut StdRng::seed_from_u64(11))?;
        assert_eq!(output.size(), image.size());
        assert_eq!(pixels(output)?, pixels(repeated)?);
    }
    assert!(RandAugment { magnitude: 31, ..Default::default() }.apply(&image).is_err());
    assert!(AugMix { mixture_width: 0, ..Default::default() }.apply(&image).is_err());
    Ok(())
}

#[test]
fn choice_order_noise_linear_and_jpeg_use_normal_transform_api() -> Result<()> {
    let input = Tensor::from_slice(&[0u8, 10, 200, 255]).view([1, 2, 2]);
    let add = |img: &Tensor| img.f_add_scalar(1);
    let multiply = |img: &Tensor| img.f_mul_scalar(2);
    let choice = RandomChoice::new(vec![Box::new(add), Box::new(multiply)], Some(vec![0., 1.]))?;
    assert_eq!(pixels(choice.apply(&input)?)?, [0, 20, 144, 254]);
    let ordered = RandomOrder(vec![Box::new(add), Box::new(multiply)]);
    let first = pixels(ordered.apply_with_rng(&input, &mut StdRng::seed_from_u64(3))?)?[0];
    assert!([1, 2].contains(&first));

    let noise = GaussianNoise { mean: -0.01, sigma: 0., clip: true };
    assert_eq!(pixels(noise.apply(&input)?)?, [0, 8, 198, 253]);
    let linear = LinearTransformation::new(
        Tensor::eye(4, (Kind::Float, Device::Cpu)) * 2.,
        Tensor::ones([4], (Kind::Float, Device::Cpu)),
    )?;
    close(linear.apply(&input.to_kind(Kind::Float))?, &[-2., 18., 398., 508.])?;

    assert_eq!(pixels(RandomInvert::new(1.).apply(&input)?)?, [255, 245, 55, 0]);
    assert_eq!(
        pixels(RandomPhotometricDistort { p: 0., ..Default::default() }.apply(&input)?)?,
        [0, 10, 200, 255]
    );
    let solid = Tensor::full([2, 1, 16, 16], 90, (Kind::Uint8, Device::Cpu));
    let decoded = Jpeg::new(82).apply(&solid)?;
    assert_eq!(decoded.size(), solid.size());
    assert!(pixels(decoded)?.iter().all(|&v| (89..=91).contains(&v)));
    assert!(Jpeg::new(0).apply(&solid).is_err());
    Ok(())
}

#[test]
fn augmentations_keep_image_and_video_wrapper_types() -> Result<()> {
    use rth_vision::tv_tensors::{Image, Video};
    let images = Image::new(Tensor::zeros([2, 3, 4, 5], (Kind::Uint8, Device::Cpu)))?;
    let (mixed, labels) = MixUp::new(2).apply(&(images, Tensor::from_slice(&[0i64, 1])))?;
    assert_eq!(mixed.tensor().size(), [2, 3, 4, 5]);
    assert_eq!(labels.size(), [2, 2]);

    let frames = Tensor::full([4, 3, 5, 5], 80, (Kind::Uint8, Device::Cpu));
    let video = Video::new(frames)?;
    let mixed = AugMix::default().apply_with_rng(&video, &mut StdRng::seed_from_u64(8))?;
    assert_eq!(mixed.tensor().size(), [4, 3, 5, 5]);
    let unequal = mixed.tensor().ne_tensor(&mixed.tensor().select(0, 0)).any();
    assert_eq!(unequal.int64_value(&[]), 0);
    Ok(())
}
