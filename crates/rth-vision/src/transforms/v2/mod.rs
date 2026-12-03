//! Torchvision v2-style transforms for images and batches of images.
//!
//! Geometry and color transforms accept the same tensor layout as the v1
//! functions. A random transform samples its parameters once per call and
//! applies them to all leading batch dimensions.

mod augmentation;
mod auto_augment;
mod geometry;
mod meta;
mod random_geometry;
mod sample_transforms;
pub mod structured;
mod temporal;
mod type_conversion;

pub use augmentation::*;
pub use auto_augment::*;
pub use geometry::{RandomResizedCrop, Resize};
pub use meta::{
    ClampBoundingBoxes, ClampKeyPoints, ConvertBoundingBoxFormat, SanitizeBoundingBoxes,
    SanitizeKeyPoints, SetClampingMode,
};
pub use random_geometry::{
    ElasticTransform, PadToShortEdge, RandomIoUCrop, RandomResize, RandomShortestSize,
    RandomZoomOut, ScaleJitter,
};
pub use temporal::UniformTemporalSubsample;
pub use type_conversion::{
    Rgb, ToDtype, ToImage, ToPILImage, ToPilImage, ToPillowImage, ToPureTensor, ToTypedImage, RGB,
};

pub use super::{
    compose, CenterCrop, ColorJitter, Compose, ErasingValue, FiveCrop, GaussianBlur, Grayscale,
    InterpolationMode, Normalize, Pad, PaddingMode, RandomAffine, RandomApply, RandomCrop,
    RandomErasing, RandomGrayscale, RandomHorizontalFlip, RandomPerspective, RandomRotation,
    RandomVerticalFlip, Size, TenCrop, Transform, TransformExt,
};

pub mod functional;
