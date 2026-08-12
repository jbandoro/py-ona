from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ona

MIN_WINDOW_SIZE = 1

BC_INTEGRATION_FILE = (
    Path(__file__).resolve().parents[0] / "data/integration.csv"
)


@pytest.mark.parametrize(
    "frequency, expected_max_window", [(1, 60), (0.5, 120), (2, 30), (80, 2)]
)
def test_get_max_window_limit(frequency, expected_max_window):
    timestamps = np.arange(0, 100, frequency, dtype=np.float64)
    assert ona.get_max_window_limit(timestamps) == expected_max_window


def test_get_max_window_limit_respects_max_window_sec():
    timestamps = np.arange(0, 100, 1, dtype=np.float64)
    assert ona.get_max_window_limit(timestamps, max_window_sec=30) == 30
    assert ona.get_max_window_limit(timestamps, max_window_sec=120) == 120


def test_calculate_window_sizes():
    values = np.random.rand(100) * 10
    max_window_size = 60
    window_sizes = ona.calculate_window_sizes(values, max_window_size)
    assert isinstance(window_sizes, np.ndarray)
    assert window_sizes.dtype == np.uint8
    assert len(window_sizes) == len(values)
    assert np.all(window_sizes % 2 == 1)
    assert window_sizes.min() >= MIN_WINDOW_SIZE
    assert window_sizes.max() <= max_window_size


def test_calculate_window_sizes_respects_min_window_size():
    values = np.random.rand(100) * 10
    window_sizes = ona.calculate_window_sizes(
        values, 60, min_window_size=5, window_smooth_width_size=10
    )
    assert window_sizes.min() >= 5


def test_apply_variable_smoothing():
    values = np.arange(10, dtype=np.float64)
    window_sizes = np.array([1, 1, 1, 1, 1, 3, 3, 3, 3, 3], dtype=np.int64)
    smoothed = ona.apply_variable_smoothing(values, window_sizes)
    assert isinstance(smoothed, np.ndarray)
    assert np.array_equal(smoothed[:5], values[:5])
    assert np.allclose(smoothed[5:], np.array([5.0, 6.0, 7.0, 8.0, 8.5]))


def test_smooth_integration():
    sample_df = pd.read_csv(BC_INTEGRATION_FILE)
    values = sample_df["blackcarbon"].to_numpy(dtype=np.float64)
    timestamps = (
        pd.to_datetime(sample_df["timestamp"], utc=True)
        .dt.tz_convert(None)
        .astype("datetime64[s]")
        .astype("int64")
        .to_numpy()
        .astype(np.float64)
    )
    smoothed = ona.smooth(values, timestamps)
    assert np.allclose(
        smoothed, sample_df["expected_ona"].to_numpy(), equal_nan=True
    )
