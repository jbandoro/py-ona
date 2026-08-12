//! ONA (Optimized Noise-reduction Averaging) smoothing for black carbon aethalometers measurements.
//!
//! ONA smoothing reduces noise in black carbon time series using a variable,
//! per-sample centered rolling mean: quiet regions get a wider window (more
//! smoothing), volatile regions get a narrower window (to preserve real signal).
//! See <https://www.epa.gov/air-research/optimized-noise-reduction-algorithm-ona-program-improves-black-carbon-particle>.
//!
//! The numeric algorithm is in [`ona`] and there is an optional `python`
//! feature that adds the PyO3 bindings.
//!
//! # Quick start
//!
//! Call [`smooth`] with your values and their timestamps (as `f64` unix
//! seconds). [`Config::default`] uses default ONA constants:
//!
//! ```
//! use ona::{smooth, Config};
//!
//! // Timestamps are f64 unix seconds; windows are row-based, so real gaps in
//! // the series never split a window — they only affect the derived max window.
//! let values = vec![0.253, -1.17, 0.971, 0.775, 4.017, -0.733, 0.366];
//! let timestamps = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
//!
//! let smoothed = smooth(&values, &timestamps, &Config::default());
//! assert_eq!(smoothed.len(), values.len());
//! ```
//!
//! # Tuning the parameters
//!
//! Override any of the five tunable parameters via [`Config`]; the rest keep
//! their defaults thanks to struct-update syntax:
//!
//! ```
//! use ona::{smooth, Config};
//!
//! let values = vec![0.253, -1.17, 0.971, 0.775, 4.017, -0.733, 0.366];
//! let timestamps = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
//!
//! let cfg = Config {
//!     max_window_sec: 30.0, // half of the default
//!     ..Config::default()   // rest unchanged
//! };
//! let smoothed = smooth(&values, &timestamps, &cfg);
//! assert_eq!(smoothed.len(), values.len());
//! ```

pub mod ona;

pub use ona::{smooth, Config};

#[cfg(feature = "python")]
mod py;
