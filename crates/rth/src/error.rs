use std::ffi::NulError;
use std::io;
use std::num::ParseIntError;

use thiserror::Error;
use zip::result::ZipError;

/// Main library error type.
#[derive(Error, Debug)]
pub enum RthError {
    /// Conversion error.
    #[error("conversion error: {0}")]
    Convert(String),

    /// Invalid file format.
    #[error("invalid file format: {0}")]
    FileFormat(String),

    /// Missing tensor with name.
    #[error("cannot find the tensor named {0} in {1}")]
    TensorNameNotFound(String, String),

    /// I/O error.
    #[error("{0}")]
    Io(#[from] io::Error),

    /// Tensor kind error.
    #[error("tensor kind error: {0}")]
    Kind(String),

    /// Missing image.
    #[error("no image found in {0}")]
    MissingImage(String),

    /// Interior NUL in a string passed to a native API.
    #[error("{0}")]
    Nul(#[from] NulError),

    /// Integer parse error.
    #[error("{0}")]
    ParseInt(#[from] ParseIntError),

    /// Invalid shape.
    #[error("invalid shape: {0}")]
    Shape(String),

    /// Unknown kind
    #[error("unknown kind: {0}")]
    UnknownKind(libc::c_int),

    /// Errors returned by the Torch C++ API.
    #[error("Internal torch error: {0}")]
    Torch(String),

    /// Zip file format error.
    #[error("{0}")]
    Zip(#[from] ZipError),

    #[error("{0}")]
    NdArray(#[from] ndarray::ShapeError),

    /// Errors returned by the safetensors library.
    #[error("safetensors error {path}: {err}")]
    SafeTensorError {
        path: String,
        #[source]
        err: safetensors::SafeTensorError,
    },

    /// An error annotated with the operation or input that failed.
    #[error("{context}: {source}")]
    Context {
        context: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

impl RthError {
    /// Adds context while preserving this error as the source.
    pub fn context(self, context: impl Into<String>) -> Self {
        Self::Context { context: context.into(), source: Box::new(self) }
    }

    /// Adds the path associated with this error.
    pub fn path_context(self, path_name: &str) -> Self {
        self.context(path_name)
    }
}
