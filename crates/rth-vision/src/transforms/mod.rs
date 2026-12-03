//! Torchvision-style transforms for image tensors.
//!
//! Transform sizes are specified as height, then width. Tensor images use
//! `[..., C, H, W]`. Decoded images from the `image` crate can use
//! [functional::pil] before conversion to tensors.

pub mod functional;
pub mod presets;
mod transforms;
pub mod v2;

pub use crate::compose;
pub use functional::{
    InterpolationMode, PaddingMode, PaletteImage, PilImageMode, PillowImage, PillowMode, Size,
};
pub use transforms::*;

pub use v2::{
    AugMix, AutoAugment, AutoAugmentPolicy, RandAugment, RandomAdjustSharpness, RandomAutocontrast,
    RandomChoice, RandomEqualize, RandomInvert, RandomOrder, RandomPosterize, RandomSolarize,
    TrivialAugmentWide,
};
pub use v2::{ToPILImage, ToPilImage, ToPillowImage};

/// Creates a [Compose] from transforms that operate on the same image type.
///
/// ```
/// use rth::Tensor;
/// use rth_vision::transforms::{compose, CenterCrop, Compose, RandomHorizontalFlip};
///
/// let pipeline: Compose<Tensor> = compose![
///     RandomHorizontalFlip::default(),
///     CenterCrop::new(32, 32),
/// ];
/// ```
#[macro_export]
macro_rules! compose {
    ($($transform:expr),* $(,)?) => {
        $crate::transforms::Compose::new(::std::vec![$(::std::boxed::Box::new($transform)),*])
    };
}
