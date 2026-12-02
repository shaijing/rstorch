use pyo3::prelude::*;
use rth_pyo3::{wrap_rth_err, PyTensor};

#[pyfunction]
fn add_one(tensor: PyTensor) -> PyResult<PyTensor> {
    let tensor = tensor.f_add_scalar(1.0).map_err(wrap_rth_err)?;
    Ok(PyTensor(tensor))
}

/// A Python module implemented in Rust using rth to manipulate PyTorch
/// objects.
#[pymodule]
fn rth_ext(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    py.import("torch")?;
    m.add_function(wrap_pyfunction!(add_one, m)?)?;
    Ok(())
}
