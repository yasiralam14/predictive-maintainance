"""Tests for the data pipeline (ETL) stage."""

import pytest
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "train_FD001.txt"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "train_processed.parquet"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def processed_data():
    if not PROCESSED_PATH.exists():
        pytest.skip(f"Processed data not found: {PROCESSED_PATH}")
    return pd.read_parquet(PROCESSED_PATH)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_load_raw_data_has_correct_columns():
    """Raw FD001 data should have 26 columns (unit_id, cycle, 3 settings, 21 sensors)."""
    if not RAW_TRAIN_PATH.exists():
        pytest.skip(f"Raw data not found: {RAW_TRAIN_PATH}")

    from src.data_pipeline import load_raw_data

    df = load_raw_data(str(RAW_TRAIN_PATH))
    assert df.shape[1] == 26, f"Expected 26 columns, got {df.shape[1]}"


def test_rul_column_range(processed_data):
    """RUL values must be between 0 and 125 (inclusive, capped)."""
    assert processed_data["rul"].min() >= 0, "RUL contains negative values"
    assert processed_data["rul"].max() <= 125, "RUL exceeds the 125 cap"


def test_no_nulls_after_cleaning(processed_data):
    """Processed data should contain zero null values."""
    null_count = processed_data.isnull().sum().sum()
    assert null_count == 0, f"Found {null_count} null values in processed data"


def test_failing_label_is_binary(processed_data):
    """The 'failing' column should only contain 0 and 1."""
    unique_vals = set(processed_data["failing"].unique())
    assert unique_vals <= {0, 1}, f"Unexpected values in 'failing': {unique_vals}"


def test_constant_sensors_removed(processed_data):
    """Constant sensors should have been dropped during cleaning."""
    constant_sensors = [
        "sensor_1",
        "sensor_5",
        "sensor_10",
        "sensor_16",
        "sensor_18",
        "sensor_19",
    ]
    remaining = [s for s in constant_sensors if s in processed_data.columns]
    assert remaining == [], f"Constant sensors still present: {remaining}"


def test_unit_count(processed_data):
    """FD001 training set should contain exactly 100 unique engines."""
    n_units = processed_data["unit_id"].nunique()
    assert n_units == 100, f"Expected 100 units, got {n_units}"
