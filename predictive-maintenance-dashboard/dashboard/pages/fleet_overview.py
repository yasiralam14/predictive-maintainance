"""Fleet Overview dashboard page -- KPIs, health distribution, and cluster analysis."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def render() -> None:
    """Render the Fleet Overview page."""
    st.header("Fleet Overview")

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

    from src.db import get_fleet_summary, get_latest_readings

    # ------------------------------------------------------------------
    # KPI cards
    # ------------------------------------------------------------------
    try:
        summary = get_fleet_summary()
    except Exception as exc:
        st.warning(f"Could not load fleet summary: {exc}")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Engines", summary["total_engines"])
    col2.metric(
        "Critical (RUL <= 30)",
        summary["critical_count"],
        delta=None,
        delta_color="inverse",
    )
    col3.metric("Watch (RUL 31-90)", summary["watch_count"])
    col4.metric("Healthy (RUL > 90)", summary["healthy_count"])

    st.divider()

    # ------------------------------------------------------------------
    # Health distribution -- horizontal bar chart
    # ------------------------------------------------------------------
    st.subheader("Health Distribution")

    health_data = pd.DataFrame(
        {
            "Status": ["Critical (RUL <= 30)", "Watch (RUL 31-90)", "Healthy (RUL > 90)"],
            "Count": [
                summary["critical_count"],
                summary["watch_count"],
                summary["healthy_count"],
            ],
        }
    )

    color_map = {
        "Critical (RUL <= 30)": "#e74c3c",
        "Watch (RUL 31-90)": "#f39c12",
        "Healthy (RUL > 90)": "#2ecc71",
    }

    fig_health = px.bar(
        health_data,
        x="Count",
        y="Status",
        orientation="h",
        color="Status",
        color_discrete_map=color_map,
        text="Count",
    )
    fig_health.update_layout(
        showlegend=False,
        yaxis_title="",
        xaxis_title="Number of Engines",
        height=250,
        margin=dict(l=0, r=20, t=10, b=10),
    )
    fig_health.update_traces(textposition="outside")

    st.plotly_chart(fig_health, use_container_width=True)

    st.divider()

    # ------------------------------------------------------------------
    # Cluster composition pie chart (if model exists)
    # ------------------------------------------------------------------
    cluster_model_path = PROJECT_ROOT / "models" / "operating_clusters.joblib"

    if cluster_model_path.exists():
        st.subheader("Operating Regime Clusters")

        try:
            import joblib

            kmeans = joblib.load(cluster_model_path)

            # Get latest readings to assign clusters
            latest = get_latest_readings()
            sensor_cols = [c for c in latest.columns if c.startswith("sensor_")]

            # Try loading the scaler if available
            scaler_path = PROJECT_ROOT / "models" / "feature_scaler.joblib"
            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
                X_scaled = scaler.transform(latest[sensor_cols])
            else:
                from sklearn.preprocessing import StandardScaler

                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(latest[sensor_cols])

            labels = kmeans.predict(X_scaled)

            cluster_counts = pd.Series(labels).value_counts().sort_index()
            cluster_df = pd.DataFrame(
                {
                    "Cluster": [f"Cluster {i}" for i in cluster_counts.index],
                    "Count": cluster_counts.values,
                }
            )

            fig_cluster = px.pie(
                cluster_df,
                names="Cluster",
                values="Count",
                title="Engine Cluster Composition",
                hole=0.3,
            )
            fig_cluster.update_layout(
                height=400,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_cluster, use_container_width=True)

        except Exception as exc:
            st.warning(f"Could not load cluster model: {exc}")
    else:
        st.info(
            "Cluster analysis is not available. "
            "Train models first (`python -m src.models`) to see operating regime clusters."
        )
