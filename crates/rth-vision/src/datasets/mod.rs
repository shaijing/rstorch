//! Vision datasets, data loaders, and sampling utilities.

pub mod annotated;
pub mod cifar;
mod cifar_pickle;
pub mod classification;
pub mod data;
pub mod digits;
pub mod fake_data;
pub mod folder;
mod geometry_files;
pub mod imagenet;
mod imagenet_archives;
#[cfg(feature = "lsun")]
pub mod lsun;
mod mat;
pub mod mnist;
pub mod official;
pub mod optical_flow;
pub mod resources;
pub mod samplers;
pub mod stereo_matching;
pub mod video;
pub mod vision;
