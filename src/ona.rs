//! Implements the black carbon ONA (Optimized Noise-reduction Algorithm)
//! smoothing numeric algorithm.
//!
//! ONA smoothing reduces noise in black carbon time series using a variable,
//! per-sample centered rolling mean: quiet regions get a wider window (more
//! smoothing), volatile regions get a narrower window (to preserve real signal).
//!
//! See <https://www.epa.gov/air-research/optimized-noise-reduction-algorithm-ona-program-improves-black-carbon-particle>.

/// Default smallest smoothing window (samples).
pub const DEFAULT_MIN_WINDOW_SIZE: f64 = 1.0;
/// Default cap on the derived max window, in seconds.
pub const DEFAULT_MAX_WINDOW_SEC: f64 = 60.0;
/// Default rolling-median width used to smooth the per-sample window sizes.
pub const DEFAULT_WINDOW_SMOOTH_WIDTH_SIZE: usize = 30;
/// Default low percentile of the delta distribution.
pub const DEFAULT_LOW_PERCENTILE: f64 = 10.0;
/// Default high percentile of the delta distribution.
pub const DEFAULT_HIGH_PERCENTILE: f64 = 90.0;

/// Tunable ONA smoothing parameters. [`Config::default`] uses default constants
/// of `min_window_size = 1.0`, `max_window_sec = 60.0`, `window_smooth_width_size = 30`,
/// `low_percentile = 10.0`, and `high_percentile = 90.0`.
///
/// These can be overriden with struct-update syntax, e.g.:
///
/// ```
/// use ona::Config;
///
/// let cfg = Config {
///     max_window_sec: 30.0,
///     window_smooth_width_size: 15,
///     ..Config::default()
/// };
/// assert_eq!(cfg.max_window_sec, 30.0);
/// assert_eq!(cfg.min_window_size, 1.0); // still default
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Smallest smoothing window (samples).
    pub min_window_size: f64,
    /// Cap on the derived max window, in seconds.
    pub max_window_sec: f64,
    /// Rolling-median width used to smooth the per-sample window sizes.
    pub window_smooth_width_size: usize,
    /// Low percentile of the delta distribution.
    pub low_percentile: f64,
    /// High percentile of the delta distribution.
    pub high_percentile: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            min_window_size: DEFAULT_MIN_WINDOW_SIZE,
            max_window_sec: DEFAULT_MAX_WINDOW_SEC,
            window_smooth_width_size: DEFAULT_WINDOW_SMOOTH_WIDTH_SIZE,
            low_percentile: DEFAULT_LOW_PERCENTILE,
            high_percentile: DEFAULT_HIGH_PERCENTILE,
        }
    }
}

/// Linear-interpolated percentile ignoring NaN (similar to `numpy.nanpercentile`
/// with the default `method="linear"`). `p` is in `[0, 100]`.
fn nan_percentile(data: &[f64], p: f64) -> f64 {
    let mut v: Vec<f64> = data.iter().copied().filter(|x| !x.is_nan()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = v.len();
    if m == 0 {
        return f64::NAN;
    }
    if m == 1 {
        return v[0];
    }
    let rank = p / 100.0 * (m as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        return v[lo];
    }
    let frac = rank - lo as f64;
    v[lo] + (v[hi] - v[lo]) * frac
}

/// Median of a slice, ignoring NaN, similar to `pandas.Series.median`.
fn median(data: &[f64]) -> f64 {
    let mut v: Vec<f64> = data.iter().copied().filter(|x| !x.is_nan()).collect();
    v.sort_by(|a, b: &f64| a.partial_cmp(b).unwrap());
    let m = v.len();
    if m == 0 {
        return f64::NAN;
    }
    if m % 2 == 1 {
        v[m / 2]
    } else {
        (v[m / 2 - 1] + v[m / 2]) / 2.0
    }
}

/// Centered window bounds `[start, end)`, similar to `pandas.rolling(window=w, center=True)`.
#[inline]
fn centered_bounds(i: usize, w: usize, n: usize) -> (usize, usize) {
    let offset = (w - 1) / 2;
    let raw_end = (i + 1 + offset) as isize;
    let raw_start = raw_end - w as isize;
    let start = raw_start.clamp(0, n as isize) as usize;
    let end = raw_end.clamp(0, n as isize) as usize;
    (start, end)
}

/// Centered rolling median with `min_periods = 1`, ignoring NaN.
fn rolling_median_centered(vals: &[f64], w: usize) -> Vec<f64> {
    let n = vals.len();
    let mut out = vec![f64::NAN; n];
    for (i, out_i) in out.iter_mut().enumerate() {
        let (start, end) = centered_bounds(i, w, n);
        let mut window: Vec<f64> = vals[start..end]
            .iter()
            .copied()
            .filter(|x| !x.is_nan())
            .collect();
        if window.is_empty() {
            continue;
        }
        window.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = window.len();
        *out_i = if m % 2 == 1 {
            window[m / 2]
        } else {
            (window[m / 2 - 1] + window[m / 2]) / 2.0
        };
    }
    out
}

/// Maximum window size derived from the sampling rate.
///
/// `median_delta_t = median(diff(timestamps))`; the result is
/// `max(min_window_size + 1, round_half_even(max_window_sec / median_delta_t))`.
///
/// ```
/// use ona::ona::get_max_window_limit;
///
/// // 1 Hz sampling with the default 60 s cap -> a 60-sample max window.
/// let ts: Vec<f64> = (0..100).map(|i| i as f64).collect();
/// assert_eq!(get_max_window_limit(&ts, 1.0, 60.0), 60);
/// // Halving the cap halves the window.
/// assert_eq!(get_max_window_limit(&ts, 1.0, 30.0), 30);
/// ```
pub fn get_max_window_limit(
    timestamps: &[f64],
    min_window_size: f64,
    max_window_sec: f64,
) -> usize {
    let diffs: Vec<f64> = timestamps.windows(2).map(|w| w[1] - w[0]).collect();
    let median_delta_t = median(&diffs);
    let max_window = (max_window_sec / median_delta_t).round_ties_even() as i64;
    std::cmp::max((min_window_size as i64) + 1, max_window) as usize
}

/// Per-sample window sizes based on signal variability. Returns odd `u8` window
/// sizes. Uses `cfg.min_window_size`, `cfg.window_smooth_width_size`,
/// `cfg.low_percentile` and `cfg.high_percentile`.
///
/// ```
/// use ona::ona::calculate_window_sizes;
/// use ona::Config;
///
/// let values = vec![0.0, 1.0, 0.5, 2.0, 1.5, 0.2, 3.0, 0.1];
/// let sizes = calculate_window_sizes(&values, 60, &Config::default());
///
/// assert_eq!(sizes.len(), values.len());
/// assert!(sizes.iter().all(|&w| w % 2 == 1)); // always odd
/// ```
pub fn calculate_window_sizes(values: &[f64], max_window_size: usize, cfg: &Config) -> Vec<u8> {
    let n = values.len();

    let mut delta = vec![0.0f64; n];
    for i in 1..n {
        delta[i] = (values[i] - values[i - 1]).abs();
    }

    let low = nan_percentile(&delta, cfg.low_percentile);
    let high = nan_percentile(&delta, cfg.high_percentile);
    let mut span = high - low;
    if span <= 0.0 {
        span = 1.0;
    }

    let min_w = cfg.min_window_size;
    let max_w = max_window_size as f64;
    let mut pre = vec![0.0f64; n];
    for i in 0..n {
        let d = delta[i];
        if d.is_nan() {
            // To match numpy's `round(nan).astype(int)` observed as 0.
            pre[i] = 0.0;
            continue;
        }
        let normalized = ((d - low) / span).clamp(0.05, 1.0);
        let ws = (min_w + (1.0 - normalized) * (max_w - min_w)).round_ties_even();
        pre[i] = ws;
    }

    let smoothed = rolling_median_centered(&pre, cfg.window_smooth_width_size);

    let mut out = vec![0u8; n];
    for i in 0..n {
        // Cast to uint8 (truncate toward zero, wrap mod 256 like numpy), then
        // force odd: `2 * (u // 2) + 1`.
        let truncated = smoothed[i].trunc() as i64;
        let as_u8 = truncated.rem_euclid(256) as u8;
        out[i] = 2 * (as_u8 / 2) + 1;
    }
    out
}

/// Apply the per-sample variable-width centered rolling mean (NaN-skipping,
/// `min_periods = 1`).
///
/// ```
/// use ona::ona::apply_variable_smoothing;
///
/// let values: Vec<f64> = (0..10).map(|x| x as f64).collect();
/// // Width 1 leaves values untouched; width 3 is a centered 3-point mean.
/// let window_sizes = vec![1u8, 1, 1, 1, 1, 3, 3, 3, 3, 3];
/// let out = apply_variable_smoothing(&values, &window_sizes);
///
/// assert_eq!(out[0], 0.0);
/// assert_eq!(out[5], 5.0); // mean of 4, 5, 6
/// ```
pub fn apply_variable_smoothing(values: &[f64], window_sizes: &[u8]) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        let size = window_sizes[i] as usize;
        if size < 1 {
            continue;
        }
        let (start, end) = centered_bounds(i, size, n);
        let mut sum = 0.0;
        let mut count = 0usize;
        for &x in &values[start..end] {
            if !x.is_nan() {
                sum += x;
                count += 1;
            }
        }
        if count > 0 {
            out[i] = sum / count as f64;
        }
    }
    out
}

/// Full ONA smoothing entry point: sorts by timestamp, derives the max window
/// size, computes per-sample window sizes, applies the variable smoothing, and
/// scatters results back to the input order.
///
/// Assumes that `timestamps` are in unix seconds and that `values` and `timestamps`
/// have the same length and are aligned.
///
/// ```
/// use ona::{smooth, Config};
///
/// let values = vec![0.253, -1.17, 0.971, 0.775, 4.017, -0.733, 0.366];
/// let timestamps = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
///
/// let smoothed = smooth(&values, &timestamps, &Config::default());
/// assert_eq!(smoothed.len(), values.len());
/// ```
pub fn smooth(values: &[f64], timestamps: &[f64], cfg: &Config) -> Vec<f64> {
    let n = values.len();
    assert_eq!(
        timestamps.len(),
        n,
        "values and timestamps must have equal length"
    );

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| timestamps[a].partial_cmp(&timestamps[b]).unwrap());

    let sorted_values: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    let sorted_ts: Vec<f64> = order.iter().map(|&i| timestamps[i]).collect();

    let max_window_size = get_max_window_limit(&sorted_ts, cfg.min_window_size, cfg.max_window_sec);
    let window_sizes = calculate_window_sizes(&sorted_values, max_window_size, cfg);
    let smoothed_sorted = apply_variable_smoothing(&sorted_values, &window_sizes);

    let mut out = vec![f64::NAN; n];
    for (k, &orig_idx) in order.iter().enumerate() {
        out[orig_idx] = smoothed_sorted[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, atol: f64) -> bool {
        (a - b).abs() <= atol
    }

    #[test]
    fn test_config_default_matches_reference_constants() {
        let cfg = Config::default();
        assert_eq!(cfg.min_window_size, 1.0);
        assert_eq!(cfg.max_window_sec, 60.0);
        assert_eq!(cfg.window_smooth_width_size, 30);
        assert_eq!(cfg.low_percentile, 10.0);
        assert_eq!(cfg.high_percentile, 90.0);
    }

    #[test]
    fn test_get_max_window_limit() {
        let cfg = Config::default();
        for (freq, expected) in [(1.0, 60usize), (0.5, 120), (2.0, 30), (80.0, 2)] {
            let mut ts = Vec::new();
            let mut t = 0.0;
            while t < 100.0 {
                ts.push(t);
                t += freq;
            }
            assert_eq!(
                get_max_window_limit(&ts, cfg.min_window_size, cfg.max_window_sec),
                expected,
                "freq={freq}"
            );
        }
    }

    #[test]
    fn test_get_max_window_limit_respects_max_window_sec() {
        // 1 Hz sampling with a 30 s cap should halve the default window.
        let ts: Vec<f64> = (0..100).map(|i| i as f64).collect();
        assert_eq!(get_max_window_limit(&ts, 1.0, 30.0), 30);
        assert_eq!(get_max_window_limit(&ts, 1.0, 120.0), 120);
    }

    #[test]
    fn test_apply_variable_smoothing() {
        let values: Vec<f64> = (0..10).map(|x| x as f64).collect();
        let window_sizes: Vec<u8> = vec![1, 1, 1, 1, 1, 3, 3, 3, 3, 3];
        let out = apply_variable_smoothing(&values, &window_sizes);
        assert_eq!(out.len(), values.len());
        for i in 0..5 {
            assert!(approx(out[i], values[i], 1e-12));
        }
        let expected = [5.0, 6.0, 7.0, 8.0, 8.5];
        for (o, e) in out[5..].iter().zip(expected) {
            assert!(approx(*o, e, 1e-12));
        }
    }

    #[test]
    fn test_calculate_window_sizes() {
        let cfg = Config::default();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let values: Vec<f64> = (0..100)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f64 / (1u64 << 31) as f64) * 10.0
            })
            .collect();
        let max_window_size = 60usize;
        let window_sizes = calculate_window_sizes(&values, max_window_size, &cfg);
        assert_eq!(window_sizes.len(), values.len());
        assert!(window_sizes.iter().all(|&w| w % 2 == 1), "all odd");
        assert!(window_sizes.iter().all(|&w| w >= 1), "min >= 1");
        assert!(
            window_sizes
                .iter()
                .all(|&w| (w as usize) <= max_window_size),
            "max <= max_window_size"
        );
    }

    #[test]
    fn test_custom_config_changes_output() {
        // A narrower smoothing width should generally change the window sizes
        // relative to the default, proving the parameter is wired through.
        let values: Vec<f64> = (0..200).map(|i| ((i * 7) % 13) as f64).collect();
        let default_cfg = Config::default();
        let custom_cfg = Config {
            window_smooth_width_size: 5,
            ..Config::default()
        };
        let default_sizes = calculate_window_sizes(&values, 60, &default_cfg);
        let custom_sizes = calculate_window_sizes(&values, 60, &custom_cfg);
        assert_ne!(default_sizes, custom_sizes);
    }

    #[test]
    fn test_calculate_window_sizes_respects_min_window_size() {
        // Mirrors the reference test that patched MIN_WINDOW_SIZE=5 and
        // WINDOW_SMOOTH_WIDTH_SIZE=10: the configured floor must be honored.
        let cfg = Config {
            min_window_size: 5.0,
            window_smooth_width_size: 10,
            ..Config::default()
        };
        let mut seed = 0x1234_5678_9abc_def0u64;
        let values: Vec<f64> = (0..100)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) as f64 / (1u64 << 31) as f64) * 10.0
            })
            .collect();
        let max_window_size = 60usize;
        let window_sizes = calculate_window_sizes(&values, max_window_size, &cfg);
        assert_eq!(window_sizes.len(), values.len());
        assert!(window_sizes.iter().all(|&w| w % 2 == 1), "all odd");
        assert!(
            window_sizes
                .iter()
                .all(|&w| w as f64 >= cfg.min_window_size),
            "min >= min_window_size"
        );
        assert!(
            window_sizes
                .iter()
                .all(|&w| (w as usize) <= max_window_size),
            "max <= max_window_size"
        );
    }

    #[test]
    fn test_smooth_sorts_and_scatters_to_input_order() {
        // `smooth` must sort by timestamp internally, then scatter results back
        // to the caller's input order. A given sample (identified by its unique
        // timestamp) must therefore get the same value regardless of input
        // ordering.
        let sorted_ts: Vec<f64> = (1..=12).map(|i| i as f64).collect();
        let sorted_vals: Vec<f64> = vec![
            0.253, -1.17, 0.971, 0.775, 4.017, -0.733, 0.366, -0.62, -2.638, 0.197, 3.814, -0.802,
        ];
        let cfg = Config::default();
        let result_sorted = smooth(&sorted_vals, &sorted_ts, &cfg);

        // A fixed non-trivial permutation of the same (value, timestamp) pairs.
        let perm = [7usize, 0, 11, 3, 9, 1, 5, 10, 2, 8, 4, 6];
        let shuffled_ts: Vec<f64> = perm.iter().map(|&i| sorted_ts[i]).collect();
        let shuffled_vals: Vec<f64> = perm.iter().map(|&i| sorted_vals[i]).collect();
        let result_shuffled = smooth(&shuffled_vals, &shuffled_ts, &cfg);

        // Each shuffled output position must match the sorted result for the
        // sample with the same timestamp (timestamps are 1..=12, so the sorted
        // index is `ts - 1`).
        for (k, &ts) in shuffled_ts.iter().enumerate() {
            let sorted_idx = (ts as usize) - 1;
            assert!(
                approx(result_shuffled[k], result_sorted[sorted_idx], 1e-12),
                "mismatch at shuffled index {k} (ts={ts})"
            );
        }
    }
}
