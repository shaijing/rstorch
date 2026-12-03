//! Torchvision-style transforms for image tensors.
//!
//! Transform sizes are specified as height, then width. Tensor images use
//! `[..., C, H, W]`. Decoded images from the `image` crate can use
//! [functional::pil] before conversion to tensors.

pub mod functional;
pub mod presets;
mod transforms;
pub mod v2;

pub use functional::{InterpolationMode, PaddingMode, PilImageMode, Size};
pub use transforms::*;

pub use v2::{
    AugMix, AutoAugment, AutoAugmentPolicy, RandAugment, RandomAdjustSharpness, RandomAutocontrast,
    RandomChoice, RandomEqualize, RandomInvert, RandomOrder, RandomPosterize, RandomSolarize,
    TrivialAugmentWide,
};
pub use v2::{ToPILImage, ToPilImage};
