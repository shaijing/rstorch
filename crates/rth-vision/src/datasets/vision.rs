//! A simple dataset structure shared by various computer vision datasets.
use rand::RngExt;
use rth::data::Iter2;
use rth::{IndexOp, Result, RthError, Tensor};

#[derive(Debug)]
pub struct Dataset {
    pub train_images: Tensor,
    pub train_labels: Tensor,
    pub test_images: Tensor,
    pub test_labels: Tensor,
    pub labels: i64,
}

impl Dataset {
    /// Adapts the training split for use with the generic data loader.
    pub fn train_dataset(&self) -> rth::Result<super::data::TensorDataset> {
        super::data::TensorDataset::new(
            self.train_images.shallow_clone(),
            self.train_labels.shallow_clone(),
        )
    }

    /// Adapts the test split for use with the generic data loader.
    pub fn test_dataset(&self) -> rth::Result<super::data::TensorDataset> {
        super::data::TensorDataset::new(
            self.test_images.shallow_clone(),
            self.test_labels.shallow_clone(),
        )
    }

    pub fn train_iter(&self, batch_size: i64) -> Iter2 {
        Iter2::new(&self.train_images, &self.train_labels, batch_size)
    }

    pub fn test_iter(&self, batch_size: i64) -> Iter2 {
        Iter2::new(&self.test_images, &self.test_labels, batch_size)
    }
}

/// Randomly applies horizontal flips
/// This expects a 4 dimension NCHW tensor and returns a tensor with
/// an identical shape.
pub fn random_flip(t: &Tensor) -> Tensor {
    try_random_flip(t).unwrap()
}

/// Fallible version of [random_flip].
pub fn try_random_flip(t: &Tensor) -> Result<Tensor> {
    let (batch, _, _, _) = t.size4().map_err(|err| err.context("flip NCHW images"))?;
    let output = t.f_zeros_like()?;
    for index in 0..batch {
        let mut output_view = output.f_i(index)?;
        let input = t.f_i(index)?;
        let src = if rand::random() { input } else { input.f_flip([2])? };
        output_view.f_copy_(&src)?;
    }
    Ok(output)
}

/// Pads NCHW images using reflections, then takes random crops.
pub fn random_crop(t: &Tensor, pad: i64) -> Tensor {
    try_random_crop(t, pad).unwrap()
}

/// Fallible version of [random_crop]. A zero padding size leaves the image unchanged.
pub fn try_random_crop(t: &Tensor, pad: i64) -> Result<Tensor> {
    let (batch, _, height, width) = t.size4().map_err(|err| err.context("crop NCHW images"))?;
    if pad == 0 {
        return Ok(t.shallow_clone());
    }
    if pad < 0 || pad >= height || pad >= width {
        return Err(RthError::Shape(format!(
            "reflection padding {pad} must be nonnegative and smaller than {height}×{width}"
        )));
    }
    let span =
        pad.checked_mul(2).ok_or_else(|| RthError::Shape("crop padding is too large".into()))?;
    let padded = t.f_reflection_pad2d([pad, pad, pad, pad])?;
    let output = t.f_zeros_like()?;
    let mut rng = rand::rng();
    for index in 0..batch {
        let start_w = rng.random_range(0..span);
        let start_h = rng.random_range(0..span);
        let src = padded.f_i((index, .., start_h..start_h + height, start_w..start_w + width))?;
        output.f_i(index)?.f_copy_(&src)?;
    }
    Ok(output)
}

/// Applies cutout by filling a random square in each NCHW image with zero.
pub fn random_cutout(t: &Tensor, sz: i64) -> Tensor {
    try_random_cutout(t, sz).unwrap()
}

/// Fallible version of [random_cutout].
pub fn try_random_cutout(t: &Tensor, sz: i64) -> Result<Tensor> {
    let (batch, _, height, width) = t.size4().map_err(|err| err.context("cut out NCHW images"))?;
    if sz < 0 || sz > height || sz > width {
        return Err(RthError::Shape(format!("cutout size {sz} does not fit {height}×{width}")));
    }
    let mut output = t.f_zeros_like()?;
    output.f_copy_(t)?;
    if sz > 0 {
        let mut rng = rand::rng();
        for index in 0..batch {
            let start_h = rng.random_range(0..=height - sz);
            let start_w = rng.random_range(0..=width - sz);
            let _ = output
                .f_i((index, .., start_h..start_h + sz, start_w..start_w + sz))?
                .f_fill_(0.0)?;
        }
    }
    Ok(output)
}

pub fn augmentation(t: &Tensor, flip: bool, crop: i64, cutout: i64) -> Tensor {
    try_augmentation(t, flip, crop.max(0), cutout.max(0)).unwrap()
}

/// Fallible version of [augmentation].
pub fn try_augmentation(t: &Tensor, flip: bool, crop: i64, cutout: i64) -> Result<Tensor> {
    if crop < 0 || cutout < 0 {
        return Err(RthError::Shape("crop and cutout sizes must be nonnegative".into()));
    }
    let mut t = t.shallow_clone();
    if flip {
        t = try_random_flip(&t)?;
    }
    if crop > 0 {
        t = try_random_crop(&t, crop)?;
    }
    if cutout > 0 {
        t = try_random_cutout(&t, cutout)?;
    }
    Ok(t)
}
