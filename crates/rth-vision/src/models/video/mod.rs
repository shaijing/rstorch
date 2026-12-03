//! Video classifiers. Inputs are laid out as `[N, C, T, H, W]`.

mod mvit;
mod resnet;
mod s3d;
mod swin;

pub use mvit::{mvit_v1_b, mvit_v2_s, Mvit, MvitVariant};
pub use resnet::{mc3_18, r2plus1d_18, r3d_18, VideoResNet};
pub use s3d::{s3d, S3D};
pub use swin::{swin3d_b, swin3d_s, swin3d_t, VideoSwin, VideoSwinConfig};
