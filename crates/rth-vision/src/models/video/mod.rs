//! Video classifiers. Inputs are laid out as `[N, C, T, H, W]`.

mod mvit;
mod resnet;
mod s3d;
mod swin;

pub use mvit::{Mvit, MvitVariant, mvit_v1_b, mvit_v2_s};
pub use resnet::{VideoResNet, mc3_18, r2plus1d_18, r3d_18};
pub use s3d::{S3D, s3d};
pub use swin::{VideoSwin, VideoSwinConfig, swin3d_b, swin3d_s, swin3d_t};
