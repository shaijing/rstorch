//! Torchvision v2-style transforms for images and batches of images.
//!
//! Geometry and color transforms accept the same tensor layout as the v1
//! functions. A random transform samples its parameters once per call and
//! applies them to all leading batch dimensions.

mod geometry;
mod type_conversion;

pub use geometry::Resize;
pub use type_conversion::{ToDtype, ToImage};

pub use super::{
    CenterCrop, ColorJitter, Compose, ErasingValue, FiveCrop, GaussianBlur, Grayscale,
    InterpolationMode, Normalize, Pad, PaddingMode, RandomAffine, RandomApply, RandomCrop,
    RandomErasing, RandomGrayscale, RandomHorizontalFlip, RandomPerspective, RandomResizedCrop,
    RandomRotation, RandomVerticalFlip, Size, TenCrop, Transform, TransformExt,
};

pub mod functional;
