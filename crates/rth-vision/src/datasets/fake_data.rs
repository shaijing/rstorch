//! Deterministic synthetic image data for testing dataset pipelines.

use std::io;

use rth::{Device, Generator, Kind, Result, Tensor};

use super::data::{invalid_index, Dataset};

/// An indexed set of random CHW byte images and class labels.
///
/// Each index uses an independent LibTorch CPU generator, so parallel
/// workers and the global random-number generator do not affect the data.
pub struct FakeData {
    size: usize,
    image_size: [i64; 3],
    num_classes: i64,
    random_offset: u64,
}

impl Default for FakeData {
    fn default() -> Self {
        Self { size: 1000, image_size: [3, 224, 224], num_classes: 10, random_offset: 0 }
    }
}

impl FakeData {
    pub fn new(
        size: usize,
        image_size: [i64; 3],
        num_classes: i64,
        random_offset: u64,
    ) -> Result<Self> {
        let valid_shape = (1..=4).contains(&image_size[0])
            && image_size.iter().all(|&dim| dim > 0)
            && image_size.into_iter().try_fold(1i64, i64::checked_mul).is_some();
        if !valid_shape || num_classes <= 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid FakeData dimensions or class count",
            )
            .into());
        }
        Ok(Self { size, image_size, num_classes, random_offset })
    }
}

impl Dataset for FakeData {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.size
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        if index >= self.size {
            return Err(invalid_index(index));
        }
        let generator = Generator::new(Device::Cpu, self.random_offset.wrapping_add(index as u64))?;
        let image = Tensor::f_randn_generator(
            self.image_size,
            Some(&generator),
            (Kind::Float, Device::Cpu),
        )?
        .f_mul_scalar(255.0)?
        .f_to_kind(Kind::Uint8)?;
        let target = Tensor::f_randint_generator(
            self.num_classes,
            [1],
            Some(&generator),
            (Kind::Int64, Device::Cpu),
        )?
        .f_int64_value(&[0])?;
        Ok((image, target))
    }
}
