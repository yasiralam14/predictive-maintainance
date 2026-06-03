"""Statistical anomaly detection on NASA C-MAPSS turbofan engine sensor data.

Uses rolling Z-score methods to flag anomalous sensor readings per engine unit,
then provides summary and clustering analysis utilities.
"""

from pathlib import Path

import pandas as pd


def detect_anomalies_zscore(
    df: pd.DataFrame,
    sensor_cols: list,
    window: int = 5,
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """Flag anomalous sensor readings using a rolling Z-score method.

    For each sensor column, grouped by unit_id, compute the rolling mean and
    rolling std over *window* cycles (min_periods=1).  A reading is anomalous
    when ``|value - rolling_mean| > z_threshold * rolling_std``.

    Parameters
    ----------
    df : pd.DataFrame
        Sensor data with at least ``unit_id``, ``cycle``, and the columns
        listed in *sensor_cols*.
    sensor_cols : list
        Sensor column names to evaluate.
    window : int, optional
        Rolling window size (default 5).
    z_threshold : float, optional
        Number of standard deviations for the anomaly threshold (default 3.0).

    Returns
    -------
    pd.DataFrame
        A copy of *df* augmented with ``{sensor}_anomaly`` (bool) columns,
        ``anomaly_count`` (int), and ``is_anomaly`` (bool).
    """
    df = df.copy()

    anomaly_cols = []
    for sensor in sensor_cols:
        grouped = df.groupby("unit_id")[sensor]
        rolling_mean = grouped.transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        rolling_std = grouped.transform(
            lambda x: x.rolling(window=window, min_periods=1).std()
        )

        col_name = f"{sensor}_anomaly"
        df[col_name] = (df[sensor] - rolling_mean).abs() > z_threshold * rolling_std
        anomaly_cols.append(col_name)

    df["anomaly_count"] = df[anomaly_cols].sum(axis=1)
    df["is_anomaly"] = df["anomaly_count"] > 0

    return df


def get_anomaly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise anomalies per engine unit.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`detect_anomalies_zscore`.

    Returns
    -------
    pd.DataFrame
        One row per ``unit_id`` with columns ``total_anomalies``,
        ``anomaly_rate``, ``first_anomaly_cycle``, and ``last_anomaly_cycle``.
    """

    def _summarise(group: pd.DataFrame) -> pd.Series:
        total_anomalies = group["anomaly_count"].sum()
        num_cycles = len(group)
        anomaly_rate = total_anomalies / num_cycles if num_cycles > 0 else 0.0

        anomaly_rows = group.loc[group["is_anomaly"]]
        first_anomaly_cycle = (
            anomaly_rows["cycle"].min() if not anomaly_rows.empty else None
        )
        last_anomaly_cycle = (
            anomaly_rows["cycle"].max() if not anomaly_rows.empty else None
        )

        return pd.Series(
            {
                "total_anomalies": total_anomalies,
                "anomaly_rate": anomaly_rate,
                "first_anomaly_cycle": first_anomaly_cycle,
                "last_anomaly_cycle": last_anomaly_cycle,
            }
        )

    summary = df.groupby("unit_id").apply(_summarise)
    return summary


def get_anomaly_details(df: pd.DataFrame, unit_id: int) -> pd.DataFrame:
    """Return anomalous rows for a specific engine unit.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`detect_anomalies_zscore`.
    unit_id : int
        Engine unit identifier.

    Returns
    -------
    pd.DataFrame
        Rows where ``is_anomaly`` is True for the given *unit_id*.
    """
    mask = (df["unit_id"] == unit_id) & (df["is_anomaly"])
    return df.loc[mask]


def analyze_anomaly_clustering(df: pd.DataFrame) -> dict:
    """Analyse whether anomalies cluster near end-of-life (last 30 cycles).

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`detect_anomalies_zscore` (must include ``rul``).

    Returns
    -------
    dict
        Keys: ``total_anomalies``, ``anomalies_near_eol``,
        ``fraction_near_eol``, ``avg_anomaly_rate``.
    """
    anomalies = df.loc[df["is_anomaly"]]
    total_anomalies = len(anomalies)
    anomalies_near_eol = int((anomalies["rul"] <= 30).sum()) if total_anomalies else 0
    fraction_near_eol = (
        anomalies_near_eol / total_anomalies if total_anomalies > 0 else 0.0
    )

    summary = get_anomaly_summary(df)
    avg_anomaly_rate = summary["anomaly_rate"].mean()

    return {
        "total_anomalies": total_anomalies,
        "anomalies_near_eol": anomalies_near_eol,
        "fraction_near_eol": fraction_near_eol,
        "avg_anomaly_rate": avg_anomaly_rate,
    }


def run_anomaly_detection(input_path: str = None) -> pd.DataFrame:
    """Load processed sensor data, run anomaly detection, and print a summary.

    Parameters
    ----------
    input_path : str, optional
        Path to a Parquet file.  Defaults to
        ``<project_root>/data/processed/train_processed.parquet``.

    Returns
    -------
    pd.DataFrame
        The augmented DataFrame with anomaly flags.
    """
    project_root = Path(__file__).resolve().parent.parent

    if input_path is None:
        input_path = project_root / "data" / "processed" / "train_processed.parquet"
    else:
        input_path = Path(input_path)

    df = pd.read_parquet(input_path)

    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

    df = detect_anomalies_zscore(df, sensor_cols)

    summary = get_anomaly_summary(df)
    clustering = analyze_anomaly_clustering(df)

    print("=== Anomaly Detection Summary ===")
    print(f"Total engines analysed : {summary.index.nunique()}")
    print(f"Total anomalies        : {clustering['total_anomalies']}")
    print(f"Avg anomaly rate       : {clustering['avg_anomaly_rate']:.4f}")
    print(f"Anomalies near EOL     : {clustering['anomalies_near_eol']}")
    print(f"Fraction near EOL      : {clustering['fraction_near_eol']:.4f}")
    print()
    print("Per-engine summary (top 10 by total_anomalies):")
    print(summary.sort_values("total_anomalies", ascending=False).head(10).to_string())

    return df


if __name__ == "__main__":
    run_anomaly_detection()
