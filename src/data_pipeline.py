"""
ETL pipeline for NASA C-MAPSS turbofan engine degradation data.

Loads raw sensor readings, cleans them, engineers the RUL (Remaining Useful
Life) target, and persists the results as Parquet files and a SQLite database.
"""

import sqlite3
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLUMNS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

RUL_CAP = 125
FAILING_THRESHOLD = 30

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------

def load_raw_data(file_path: str) -> pd.DataFrame:
    """Load a whitespace-delimited C-MAPSS file and assign column names.

    Parameters
    ----------
    file_path : str
        Path to the raw text file (e.g. ``train_FD001.txt``).

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(file_path, sep=r"\s+", header=None, names=COLUMNS)
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------

def identify_constant_sensors(df: pd.DataFrame, threshold: float = 0.001) -> list:
    """Return column names whose standard deviation is below *threshold*.

    For the FD001 dataset the expected constant sensors are:
    sensor_1, sensor_5, sensor_6, sensor_10, sensor_16, sensor_18, sensor_19.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that contains the sensor columns.
    threshold : float, optional
        Columns with ``std < threshold`` are considered constant.

    Returns
    -------
    list of str
    """
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    stds = df[sensor_cols].std()
    return stds[stds < threshold].index.tolist()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop constant sensors, verify no nulls, sort by unit_id and cycle.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    constant_cols = identify_constant_sensors(df)
    df = df.drop(columns=constant_cols)

    assert df.isnull().sum().sum() == 0, "Unexpected null values found in data"

    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    return df


def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the Remaining Useful Life for each row.

    RUL = max_cycle_for_unit - current_cycle, capped at ``RUL_CAP`` (125).
    A binary ``failing`` column is added: 1 when RUL <= 30, else 0.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``unit_id`` and ``cycle`` columns.

    Returns
    -------
    pd.DataFrame
    """
    max_cycles = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.merge(max_cycles, on="unit_id", how="left")
    df["rul"] = df["max_cycle"] - df["cycle"]
    df["rul"] = df["rul"].clip(upper=RUL_CAP)
    df["failing"] = (df["rul"] <= FAILING_THRESHOLD).astype(int)
    df = df.drop(columns=["max_cycle"])
    return df


# ---------------------------------------------------------------------------
# Test-data handling
# ---------------------------------------------------------------------------

def process_test_data(test_path: str, rul_path: str) -> pd.DataFrame:
    """Load test data and true RUL values, compute per-cycle RUL.

    The RUL file contains one integer per line (no header).  Line *N*
    corresponds to the true remaining cycles for unit *N* **at its last
    recorded cycle** in the test set.

    For each cycle the RUL is:
        max_cycle_in_test + true_rul - current_cycle
    capped at ``RUL_CAP``.

    Parameters
    ----------
    test_path : str
        Path to the test data file (e.g. ``test_FD001.txt``).
    rul_path : str
        Path to the true RUL file (e.g. ``RUL_FD001.txt``).

    Returns
    -------
    pd.DataFrame
    """
    df = load_raw_data(test_path)
    df = clean_data(df)

    # True RUL at the last observed cycle for each unit
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["true_rul"])
    rul_df["unit_id"] = range(1, len(rul_df) + 1)

    # Max cycle per unit in the test set
    max_cycles = df.groupby("unit_id")["cycle"].max().rename("max_cycle").reset_index()

    df = df.merge(max_cycles, on="unit_id", how="left")
    df = df.merge(rul_df, on="unit_id", how="left")

    df["rul"] = df["max_cycle"] + df["true_rul"] - df["cycle"]
    df["rul"] = df["rul"].clip(upper=RUL_CAP)
    df["failing"] = (df["rul"] <= FAILING_THRESHOLD).astype(int)

    df = df.drop(columns=["max_cycle", "true_rul"])
    return df


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def save_to_parquet(df: pd.DataFrame, path: str) -> None:
    """Save a DataFrame to Parquet format.

    Parameters
    ----------
    df : pd.DataFrame
    path : str
        Destination file path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def save_to_sqlite(df: pd.DataFrame, db_path: str, table_name: str) -> None:
    """Save a DataFrame to a SQLite table (replace if exists).

    Parameters
    ----------
    df : pd.DataFrame
    db_path : str
        Path to the SQLite database file.
    table_name : str
        Target table name.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """Run the full ETL pipeline for the FD001 dataset.

    * Loads raw train and test data from ``data/raw/``
    * Cleans sensor readings and engineers RUL targets
    * Saves processed data to Parquet and SQLite under ``data/processed/``
    * Prints summary statistics to stdout
    """
    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"

    # --- Train data ---------------------------------------------------------
    print("Loading training data ...")
    train_df = load_raw_data(str(raw_dir / "train_FD001.txt"))

    print("Identifying constant sensors ...")
    constant = identify_constant_sensors(train_df)
    print(f"  Constant sensors ({len(constant)}): {constant}")

    print("Cleaning training data ...")
    train_df = clean_data(train_df)

    print("Adding RUL labels ...")
    train_df = add_rul(train_df)

    train_parquet = processed_dir / "train_processed.parquet"
    save_to_parquet(train_df, str(train_parquet))
    print(f"  Saved training data to {train_parquet}")

    # --- Test data ----------------------------------------------------------
    print("Processing test data ...")
    test_df = process_test_data(
        str(raw_dir / "test_FD001.txt"),
        str(raw_dir / "RUL_FD001.txt"),
    )

    test_parquet = processed_dir / "test_processed.parquet"
    save_to_parquet(test_df, str(test_parquet))
    print(f"  Saved test data to {test_parquet}")

    # --- SQLite -------------------------------------------------------------
    db_path = processed_dir / "equipment.db"
    save_to_sqlite(train_df, str(db_path), "sensor_readings")
    save_to_sqlite(test_df, str(db_path), "test_readings")
    print(f"  Saved both datasets to {db_path}")

    # --- Summary ------------------------------------------------------------
    print("\n===== Pipeline Summary =====")
    print(f"Training set : {train_df.shape[0]:,} rows, {train_df.shape[1]} columns")
    print(f"Test set     : {test_df.shape[0]:,} rows, {test_df.shape[1]} columns")
    print(f"Train units  : {train_df['unit_id'].nunique()}")
    print(f"Test units   : {test_df['unit_id'].nunique()}")
    print(f"Train RUL    : min={train_df['rul'].min()}, "
          f"max={train_df['rul'].max()}, "
          f"mean={train_df['rul'].mean():.1f}")
    print(f"Test RUL     : min={test_df['rul'].min()}, "
          f"max={test_df['rul'].max()}, "
          f"mean={test_df['rul'].mean():.1f}")
    print(f"Train failing: {train_df['failing'].sum():,} / {len(train_df):,} "
          f"({train_df['failing'].mean() * 100:.1f}%)")
    print(f"Test failing : {test_df['failing'].sum():,} / {len(test_df):,} "
          f"({test_df['failing'].mean() * 100:.1f}%)")
    print("===== Done =====")


if __name__ == "__main__":
    run_pipeline()
