use std::error::Error;
use std::path::Path;

use rth::{Result, RthError};

pub(crate) fn external_error(
    context: impl Into<String>,
    source: impl Error + Send + Sync + 'static,
) -> RthError {
    RthError::Context { context: context.into(), source: Box::new(source) }
}

pub(crate) fn with_path<T>(
    operation: &str,
    path: &Path,
    run: impl FnOnce() -> Result<T>,
) -> Result<T> {
    run().map_err(|err| err.context(format!("{operation} {}", path.display())))
}
