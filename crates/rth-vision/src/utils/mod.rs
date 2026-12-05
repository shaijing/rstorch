//! Image grids and visualization of vision tensors.

mod drawing;
mod flow;
mod grid;

pub use drawing::*;
pub use flow::flow_to_image;
pub use grid::{GridInput, GridOptions, make_grid, save_image, write_image};

fn invalid(message: impl Into<String>) -> rth::RthError {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into()).into()
}
