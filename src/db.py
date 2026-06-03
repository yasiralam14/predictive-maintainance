"""SQLite utility module for the predictive maintenance dashboard."""

import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "equipment.db"


def get_connection() -> sqlite3.Connection:
    """Return a connection to equipment.db."""
    return sqlite3.connect(DB_PATH)


def query_df(sql: str, params=None) -> pd.DataFrame:
    """Execute a SQL query and return the result as a pandas DataFrame."""
    conn = get_connection()
    try:
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
    return df


def get_all_units() -> list[int]:
    """Return a sorted list of all unique unit_ids from sensor_readings."""
    df = query_df("SELECT DISTINCT unit_id FROM sensor_readings ORDER BY unit_id")
    return df["unit_id"].tolist()


def get_unit_data(unit_id: int) -> pd.DataFrame:
    """Return all rows for a specific unit, ordered by cycle."""
    return query_df(
        "SELECT * FROM sensor_readings WHERE unit_id = ? ORDER BY cycle",
        params=(unit_id,),
    )


def get_latest_readings() -> pd.DataFrame:
    """Return the last-cycle row for each unit (current state)."""
    sql = """
        SELECT s.*
        FROM sensor_readings s
        INNER JOIN (
            SELECT unit_id, MAX(cycle) AS max_cycle
            FROM sensor_readings
            GROUP BY unit_id
        ) latest
        ON s.unit_id = latest.unit_id AND s.cycle = latest.max_cycle
        ORDER BY s.unit_id
    """
    return query_df(sql)


def get_fleet_summary() -> dict:
    """Return a summary dict with fleet-level statistics.

    Keys: total_engines, critical_count (rul<=30), watch_count (31-90),
          healthy_count (rul>90), avg_rul.
    """
    df = get_latest_readings()
    total_engines = len(df)
    critical_count = int((df["rul"] <= 30).sum())
    watch_count = int(((df["rul"] > 30) & (df["rul"] <= 90)).sum())
    healthy_count = int((df["rul"] > 90).sum())
    avg_rul = float(df["rul"].mean()) if total_engines > 0 else 0.0

    return {
        "total_engines": total_engines,
        "critical_count": critical_count,
        "watch_count": watch_count,
        "healthy_count": healthy_count,
        "avg_rul": avg_rul,
    }


def get_test_predictions() -> pd.DataFrame:
    """Query the test_readings table and return all rows."""
    return query_df("SELECT * FROM test_readings")
