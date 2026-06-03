"""Tests for the feature engineering stage."""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "train_processed.parquet"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "features.parquet"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def feature_data():
    if not FEATURES_PATH.exists():
        pytest.skip(f"Feature data not found: {FEATURES_PATH}")
    return pd.read_parquet(FEATURES_PATH)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_rolling_features_no_cross_engine_leak():
    """Rolling features must be computed within each unit; no cross-unit data leakage."""
    from src.feature_engineering import compute_rolling_features

    # Build a small two-unit DataFrame with a single sensor
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2, 2],
            "cycle": [1, 2, 3, 1, 2, 3],
            "sensor_2": [100.0, 110.0, 120.0, 900.0, 910.0, 920.0],
        }
    )

    result = compute_rolling_features(df, sensor_cols=["sensor_2"], window=3)

    # Unit 1 rows (indices 0-2): rolling mean should use ONLY unit 1 values
    unit1 = result[result["unit_id"] == 1]
    unit2 = result[result["unit_id"] == 2]

    # At cycle 3 for unit 1 the rolling mean over window=3 should be
    # mean(100, 110, 120) = 110.0 -- nowhere near unit 2's ~900 range.
    unit1_last_mean = unit1.iloc[-1]["sensor_2_rolling_mean_3"]
    assert unit1_last_mean == pytest.approx(110.0, abs=1.0), (
        f"Unit 1 rolling mean is {unit1_last_mean}; expected ~110 (possible cross-unit leak)"
    )

    # Similarly, unit 2's rolling mean should reflect only its own values.
    unit2_last_mean = unit2.iloc[-1]["sensor_2_rolling_mean_3"]
    assert unit2_last_mean == pytest.approx(910.0, abs=1.0), (
        f"Unit 2 rolling mean is {unit2_last_mean}; expected ~910 (possible cross-unit leak)"
    )


def test_feature_count(feature_data):
    """Feature DataFrame should have at least 30 columns (more than raw processed data)."""
    n_cols = feature_data.shape[1]
    assert n_cols >= 30, (
        f"Expected at least 30 feature columns, got {n_cols}"
    )


def test_no_nulls_in_features(feature_data):
    """Feature data should contain zero null values after engineering."""
    null_count = feature_data.isnull().sum().sum()
    assert null_count == 0, f"Found {null_count} null values in feature data"
