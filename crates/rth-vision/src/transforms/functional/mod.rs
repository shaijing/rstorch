//! Stateless transforms for tensors in `[..., C, H, W]` layout.

mod color;
mod geometry;
pub mod pil;
mod pillow_image;
mod type_conversion;
mod warp;

pub use color::*;
pub use geometry::*;
pub use pillow_image::*;
pub use type_conversion::*;
pub use warp::*;

use rth::{Kind, Result, RthError, Tensor};
use std::io;

pub(super) fn invalid(message: &str) -> RthError {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}

pub(super) fn dimensions(img: &Tensor) -> Result<[i64; 3]> {
    match img.size().as_slice() {
        [.., c, h, w] if *c > 0 && *h > 0 && *w > 0 => Ok([*c, *h, *w]),
        _ => Err(RthError::Shape("expected a nonempty [..., C, H, W] image".into())),
    }
}

pub(super) fn float_kind(kind: Kind) -> bool {
    matches!(kind, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double)
}
