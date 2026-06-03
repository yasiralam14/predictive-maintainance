"""Feature engineering module for predictive maintenance (NASA C-MAPSS FD001).

Transforms processed sensor data into ML-ready features via rolling statistics,
rate-of-change signals, aggregate summaries, and correlation-based selection.
"""

from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# 1. Rolling window features
# ---------------------------------------------------------------------------

def compute_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list,
    window: int = 5,
) -> pd.DataFrame:
    """Add rolling mean, std, max, and min for each sensor, grouped by unit_id.

    Uses ``min_periods=1`` so early cycles still produce valid values.
    """
    df = df.copy()
    for sensor in sensor_cols:
        grouped = df.groupby("unit_id")[sensor]
        rolling = grouped.rolling(window=window, min_periods=1)
        df[f"{sensor}_rolling_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"{sensor}_rolling_std_{window}"] = rolling.std().reset_index(level=0, drop=True)
        df[f"{sensor}_rolling_max_{window}"] = rolling.max().reset_index(level=0, drop=True)
        df[f"{sensor}_rolling_min_{window}"] = rolling.min().reset_index(level=0, drop=True)
    # Rolling std with min_periods=1 yields NaN for the very first row; fill with 0.
    std_cols = [c for c in df.columns if c.endswith(f"_rolling_std_{window}")]
    df[std_cols] = df[std_cols].fillna(0)
    return df


# ---------------------------------------------------------------------------
# 2. Rate of change (first-order difference)
# ---------------------------------------------------------------------------

def compute_rate_of_change(
    df: pd.DataFrame,
    sensor_cols: list,
) -> pd.DataFrame:
    """Add ``{sensor}_rate_of_change`` columns (diff within each unit)."""
    df = df.copy()
    for sensor in sensor_cols:
        df[f"{sensor}_rate_of_change"] = (
            df.groupby("unit_id")[sensor]
            .diff(1)
            .fillna(0)
        )
    return df


# ---------------------------------------------------------------------------
# 3. Aggregate / cross-sensor features
# ---------------------------------------------------------------------------

def compute_aggregate_features(
    df: pd.DataFrame,
    sensor_cols: list,
) -> pd.DataFrame:
    """Add row-level sensor summary statistics and a normalised cycle counter."""
    df = df.copy()
    df["sensor_avg_all"] = df[sensor_cols].mean(axis=1)
    df["sensor_std_all"] = df[sensor_cols].std(axis=1)

    max_cycle = df["cycle"].max()  # 362 for FD001 training set
    df["cycle_normalized"] = df["cycle"] / max_cycle
    return df


# ---------------------------------------------------------------------------
# 4. Correlation-based feature selection
# ---------------------------------------------------------------------------

def select_features(
    df: pd.DataFrame,
    target: str = "rul",
    threshold: float = 0.05,
) -> tuple[pd.DataFrame, list]:
    """Drop numeric features whose absolute correlation with *target* < *threshold*.

    Columns ``unit_id``, ``cycle``, ``rul``, and ``failing`` are always kept.
    Returns ``(filtered_df, list_of_dropped_feature_names)``.
    """
    keep_always = {"unit_id", "cycle", "rul", "failing"}
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    candidates = [c for c in numeric_cols if c not in keep_always]

    correlations = df[candidates].corrwith(df[target]).abs()
    to_drop = correlations[correlations < threshold].index.tolist()

    filtered_df = df.drop(columns=to_drop)
    return filtered_df, to_drop


# ---------------------------------------------------------------------------
# 5. Pipeline entry-point
# ---------------------------------------------------------------------------

def run_feature_engineering(
    input_path: str = None,
    output_path: str = None,
) -> pd.DataFrame:
    """Execute the full feature-engineering pipeline and persist the result.

    Parameters
    ----------
    input_path : str, optional
        Path to the processed training parquet.  Defaults to
        ``<project_root>/data/processed/train_processed.parquet``.
    output_path : str, optional
        Destination parquet path.  Defaults to
        ``<project_root>/data/processed/features.parquet``.
    """
    project_root = Path(__file__).resolve().parent.parent

    if input_path is None:
        input_path = project_root / "data" / "processed" / "train_processed.parquet"
    else:
        input_path = Path(input_path)

    if output_path is None:
        output_path = project_root / "data" / "processed" / "features.parquet"
    else:
        output_path = Path(output_path)

    df = pd.read_parquet(input_path)

    # Identify sensor columns present in the data
    sensor_cols = sorted([c for c in df.columns if c.startswith("sensor_")])

    # Apply transformations in order
    df = compute_rolling_features(df, sensor_cols)
    df = compute_rate_of_change(df, sensor_cols)
    df = compute_aggregate_features(df, sensor_cols)
    df, dropped = select_features(df)

    if dropped:
        print(f"Feature selection dropped {len(dropped)} low-correlation features: {dropped}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Features saved to {output_path}  ({df.shape[0]} rows, {df.shape[1]} cols)")

    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_feature_engineering()
