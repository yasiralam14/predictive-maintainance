"""Unit Drilldown dashboard page -- per-engine sensor analysis and anomaly detection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def render() -> None:
    """Render the Unit Drilldown page."""
    st.header("Unit Drilldown")

    # ------------------------------------------------------------------
    # Guard: database must exist
    # ------------------------------------------------------------------
    from src.db import DB_PATH

    if not DB_PATH.exists():
        st.warning(
            "The equipment database has not been created yet. "
            "Run the data pipeline first (`python -m src.data_pipeline`)."
        )
        return

    from src.db import get_all_units, get_unit_data

    # ------------------------------------------------------------------
    # Sidebar -- unit selector
    # ------------------------------------------------------------------
    try:
        units = get_all_units()
    except Exception as exc:
        st.warning(f"Could not load unit list: {exc}")
        return

    if not units:
        st.warning("No engine units found in the database.")
        return

    unit_id = st.sidebar.selectbox("Select Engine Unit", units)

    # ------------------------------------------------------------------
    # Load unit data
    # ------------------------------------------------------------------
    try:
        df = get_unit_data(unit_id)
    except Exception as exc:
        st.warning(f"Could not load data for unit {unit_id}: {exc}")
        return

    if df.empty:
        st.warning(f"No data available for unit {unit_id}.")
        return

    # ------------------------------------------------------------------
    # Key stats
    # ------------------------------------------------------------------
    last_row = df.iloc[-1]
    current_cycle = int(last_row["cycle"])
    predicted_rul = int(last_row["rul"])
    failure_status = "Failing" if last_row.get("failing", 0) == 1 else "Normal"

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Cycle", current_cycle)
    col2.metric("Predicted RUL", f"{predicted_rul} cycles")
    col3.metric("Status", failure_status)

    st.divider()

    # ------------------------------------------------------------------
    # Sensor columns
    # ------------------------------------------------------------------
    sensor_cols = sorted([c for c in df.columns if c.startswith("sensor_")])

    if not sensor_cols:
        st.warning("No sensor columns found in the data.")
        return

    # ------------------------------------------------------------------
    # Sensor selection
    # ------------------------------------------------------------------
    st.subheader("Sensor Time Series")

    default_sensors = sensor_cols[:3] if len(sensor_cols) >= 3 else sensor_cols
    selected_sensors = st.multiselect(
        "Select sensors to display",
        sensor_cols,
        default=default_sensors,
    )

    if not selected_sensors:
        st.info("Select at least one sensor to display the time series.")
        return

    # ------------------------------------------------------------------
    # Rolling statistics overlay option
    # ------------------------------------------------------------------
    show_bands = st.checkbox("Overlay rolling mean +/- 2*std bands", value=False)

    # ------------------------------------------------------------------
    # Anomaly detection
    # ------------------------------------------------------------------
    from src.anomaly_detection import detect_anomalies_zscore

    try:
        anomaly_df = detect_anomalies_zscore(df, selected_sensors)
    except Exception as exc:
        st.warning(f"Anomaly detection failed: {exc}")
        anomaly_df = df.copy()
        anomaly_df["is_anomaly"] = False

    # ------------------------------------------------------------------
    # Build chart
    # ------------------------------------------------------------------
    fig = go.Figure()

    for sensor in selected_sensors:
        # Main sensor line
        fig.add_trace(
            go.Scatter(
                x=anomaly_df["cycle"],
                y=anomaly_df[sensor],
                mode="lines",
                name=sensor,
                line=dict(width=1.5),
            )
        )

        # Rolling mean +/- 2*std bands
        if show_bands:
            window = 5
            rolling_mean = anomaly_df[sensor].rolling(window=window, min_periods=1).mean()
            rolling_std = anomaly_df[sensor].rolling(window=window, min_periods=1).std().fillna(0)

            upper_band = rolling_mean + 2 * rolling_std
            lower_band = rolling_mean - 2 * rolling_std

            fig.add_trace(
                go.Scatter(
                    x=anomaly_df["cycle"],
                    y=upper_band,
                    mode="lines",
                    name=f"{sensor} +2std",
                    line=dict(width=0.5, dash="dash"),
                    opacity=0.4,
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=anomaly_df["cycle"],
                    y=lower_band,
                    mode="lines",
                    name=f"{sensor} -2std",
                    line=dict(width=0.5, dash="dash"),
                    opacity=0.4,
                    fill="tonexty",
                    fillcolor="rgba(128, 128, 128, 0.1)",
                    showlegend=False,
                )
            )

        # Anomaly markers
        anomaly_col = f"{sensor}_anomaly"
        if anomaly_col in anomaly_df.columns:
            anomaly_points = anomaly_df[anomaly_df[anomaly_col]]
            if not anomaly_points.empty:
                fig.add_trace(
                    go.Scatter(
                        x=anomaly_points["cycle"],
                        y=anomaly_points[sensor],
                        mode="markers",
                        name=f"{sensor} anomalies",
                        marker=dict(color="red", size=8, symbol="x"),
                    )
                )

    fig.update_layout(
        title=f"Sensor Readings -- Engine Unit {unit_id}",
        xaxis_title="Cycle",
        yaxis_title="Sensor Value",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=50, b=20),
    )

    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # Anomaly summary
    # ------------------------------------------------------------------
    if "is_anomaly" in anomaly_df.columns:
        total_anomalies = int(anomaly_df["is_anomaly"].sum())
        if total_anomalies > 0:
            st.warning(
                f"Detected **{total_anomalies}** anomalous reading(s) "
                f"across {len(selected_sensors)} selected sensor(s)."
            )
        else:
            st.success("No anomalies detected for the selected sensors.")
