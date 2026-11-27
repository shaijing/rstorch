//! Tensor archive and file-format support.

mod archive;
mod npy;
mod safetensors;
mod stream;

pub(crate) use stream::ReadSeekAdapter;
