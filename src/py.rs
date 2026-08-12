//! PyO3 bindings for ONA
//!
//! Instead of a configurable [`Config`], the python library uses kwargs that default
//! to the same constants.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ona as core;
use crate::ona::Config;

/// Borrow a contiguous 1-D `f64` slice from a numpy array, or raise `ValueError`
fn as_f64_slice<'a>(name: &str, arr: &'a PyReadonlyArray1<'a, f64>) -> PyResult<&'a [f64]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!("`{name}` must be a contiguous 1-D float64 array"))
    })
}

/// Full ONA smoothing
#[pyfunction]
#[pyo3(signature = (
    values,
    timestamps,
    *,
    min_window_size = core::DEFAULT_MIN_WINDOW_SIZE,
    max_window_sec = core::DEFAULT_MAX_WINDOW_SEC,
    window_smooth_width_size = core::DEFAULT_WINDOW_SMOOTH_WIDTH_SIZE,
    low_percentile = core::DEFAULT_LOW_PERCENTILE,
    high_percentile = core::DEFAULT_HIGH_PERCENTILE,
))]
#[allow(clippy::too_many_arguments)]
fn smooth<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    timestamps: PyReadonlyArray1<'py, f64>,
    min_window_size: f64,
    max_window_sec: f64,
    window_smooth_width_size: usize,
    low_percentile: f64,
    high_percentile: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = as_f64_slice("values", &values)?;
    let timestamps = as_f64_slice("timestamps", &timestamps)?;
    if values.len() != timestamps.len() {
        return Err(PyValueError::new_err(
            "`values` and `timestamps` must have the same length",
        ));
    }
    let cfg = Config {
        min_window_size,
        max_window_sec,
        window_smooth_width_size,
        low_percentile,
        high_percentile,
    };
    Ok(core::smooth(values, timestamps, &cfg).into_pyarray(py))
}

/// Maximum window size derived from the sampling rate.
#[pyfunction]
#[pyo3(signature = (
    timestamps,
    *,
    min_window_size = core::DEFAULT_MIN_WINDOW_SIZE,
    max_window_sec = core::DEFAULT_MAX_WINDOW_SEC,
))]
fn get_max_window_limit(
    timestamps: PyReadonlyArray1<'_, f64>,
    min_window_size: f64,
    max_window_sec: f64,
) -> PyResult<usize> {
    let timestamps = as_f64_slice("timestamps", &timestamps)?;
    Ok(core::get_max_window_limit(
        timestamps,
        min_window_size,
        max_window_sec,
    ))
}

/// Per-sample odd window sizes based on signal variability
#[pyfunction]
#[pyo3(signature = (
    values,
    max_window_size,
    *,
    min_window_size = core::DEFAULT_MIN_WINDOW_SIZE,
    window_smooth_width_size = core::DEFAULT_WINDOW_SMOOTH_WIDTH_SIZE,
    low_percentile = core::DEFAULT_LOW_PERCENTILE,
    high_percentile = core::DEFAULT_HIGH_PERCENTILE,
))]
#[allow(clippy::too_many_arguments)]
fn calculate_window_sizes<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    max_window_size: usize,
    min_window_size: f64,
    window_smooth_width_size: usize,
    low_percentile: f64,
    high_percentile: f64,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let values = as_f64_slice("values", &values)?;
    let cfg = Config {
        min_window_size,
        max_window_sec: core::DEFAULT_MAX_WINDOW_SEC,
        window_smooth_width_size,
        low_percentile,
        high_percentile,
    };
    Ok(core::calculate_window_sizes(values, max_window_size, &cfg).into_pyarray(py))
}

/// Apply the per-sample variable-width centered rolling mean
#[pyfunction]
fn apply_variable_smoothing<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    window_sizes: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = as_f64_slice("values", &values)?;
    let sizes = window_sizes.as_slice().map_err(|_| {
        PyValueError::new_err("`window_sizes` must be a contiguous 1-D int64 array")
    })?;
    if values.len() != sizes.len() {
        return Err(PyValueError::new_err(
            "`values` and `window_sizes` must have the same length",
        ));
    }
    let sizes: Vec<u8> = sizes.iter().map(|&w| w as u8).collect();
    Ok(core::apply_variable_smoothing(values, &sizes).into_pyarray(py))
}

#[pymodule]
fn ona(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    m.add_function(wrap_pyfunction!(get_max_window_limit, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_window_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(apply_variable_smoothing, m)?)?;
    Ok(())
}
