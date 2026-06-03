"""Reusable Plotly chart functions for the predictive maintenance dashboard.

Every function returns a ``plotly.graph_objects.Figure`` so that callers can
decide how and where to render it (e.g. ``st.plotly_chart(fig)``).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Consistent colour palette
# ---------------------------------------------------------------------------
COLOR_HEALTHY = "#2ecc71"   # green
COLOR_WATCH = "#f39c12"     # orange / yellow
COLOR_CRITICAL = "#e74c3c"  # red


# ---------------------------------------------------------------------------
# 1. Sensor time-series
# ---------------------------------------------------------------------------

def sensor_time_series(
    df,
    sensor_cols: List[str],
    unit_id: Optional[int] = None,
) -> go.Figure:
    """Multi-line chart of sensor values over cycles.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``cycle`` column and the columns listed in *sensor_cols*.
        If *unit_id* is provided the frame should also contain ``unit_id``.
    sensor_cols : list of str
        Sensor column names to plot.
    unit_id : int, optional
        If given, the data is filtered to that unit before plotting.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        import pandas as pd  # noqa: F401 -- used only for type narrowing

        plot_df = df.copy()
        if unit_id is not None:
            plot_df = plot_df[plot_df["unit_id"] == unit_id]

        fig = go.Figure()
        for col in sensor_cols:
            fig.add_trace(
                go.Scatter(
                    x=plot_df["cycle"],
                    y=plot_df[col],
                    mode="lines",
                    name=col,
                )
            )

        title = "Sensor Readings over Cycles"
        if unit_id is not None:
            title += f" (Unit {unit_id})"

        fig.update_layout(
            title=title,
            xaxis_title="Cycle",
            yaxis_title="Sensor Value",
            legend_title="Sensor",
            hovermode="x unified",
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="Sensor Time Series (no data)")


# ---------------------------------------------------------------------------
# 2. Health distribution (horizontal bar)
# ---------------------------------------------------------------------------

def health_distribution_chart(
    healthy: int,
    watch: int,
    critical: int,
) -> go.Figure:
    """Horizontal bar chart showing fleet health distribution.

    Parameters
    ----------
    healthy : int
        Count of healthy units (RUL > 90).
    watch : int
        Count of units on watch (30 < RUL <= 90).
    critical : int
        Count of critical units (RUL <= 30).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        categories = ["Critical", "Watch", "Healthy"]
        values = [critical, watch, healthy]
        colors = [COLOR_CRITICAL, COLOR_WATCH, COLOR_HEALTHY]

        fig = go.Figure(
            go.Bar(
                x=values,
                y=categories,
                orientation="h",
                marker_color=colors,
                text=values,
                textposition="auto",
            )
        )
        fig.update_layout(
            title="Fleet Health Distribution",
            xaxis_title="Number of Units",
            yaxis_title="",
            showlegend=False,
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="Health Distribution (no data)")


# ---------------------------------------------------------------------------
# 3. Cluster pie chart
# ---------------------------------------------------------------------------

def cluster_pie_chart(labels: Sequence) -> go.Figure:
    """Pie chart of cluster (or category) distribution.

    Parameters
    ----------
    labels : array-like
        Iterable of cluster/category labels (one per observation).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        import pandas as pd

        counts = pd.Series(labels).value_counts()
        fig = go.Figure(
            go.Pie(
                labels=counts.index.astype(str),
                values=counts.values,
                hole=0.3,
            )
        )
        fig.update_layout(title="Cluster Distribution")
        return fig
    except Exception:
        return go.Figure().update_layout(title="Cluster Distribution (no data)")


# ---------------------------------------------------------------------------
# 4. Confusion-matrix heatmap
# ---------------------------------------------------------------------------

def confusion_matrix_heatmap(
    cm,
    labels: List[str] | None = None,
) -> go.Figure:
    """Plotly heatmap of a confusion matrix.

    Parameters
    ----------
    cm : array-like (2D)
        Confusion matrix (e.g. from ``sklearn.metrics.confusion_matrix``).
    labels : list of str, optional
        Axis labels.  Defaults to ``['Healthy', 'Failing']``.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if labels is None:
        labels = ["Healthy", "Failing"]

    try:
        cm_array = np.array(cm)
        fig = go.Figure(
            go.Heatmap(
                z=cm_array,
                x=labels,
                y=labels,
                colorscale="RdYlGn_r",
                text=cm_array,
                texttemplate="%{text}",
                hovertemplate="Predicted: %{x}<br>Actual: %{y}<br>Count: %{z}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="Confusion Matrix (no data)")


# ---------------------------------------------------------------------------
# 5. Feature importance
# ---------------------------------------------------------------------------

def feature_importance_chart(
    feature_names: List[str],
    importances: Sequence[float],
    top_n: int = 15,
) -> go.Figure:
    """Horizontal bar chart of feature importances.

    Parameters
    ----------
    feature_names : list of str
    importances : array-like of float
    top_n : int, optional
        Show only the *top_n* most important features (default 15).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        import pandas as pd

        imp_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        )
        imp_df = imp_df.nlargest(top_n, "importance").sort_values("importance")

        fig = go.Figure(
            go.Bar(
                x=imp_df["importance"],
                y=imp_df["feature"],
                orientation="h",
                marker_color="#3498db",
            )
        )
        fig.update_layout(
            title=f"Top {top_n} Feature Importances",
            xaxis_title="Importance",
            yaxis_title="",
            height=max(400, top_n * 28),
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="Feature Importance (no data)")


# ---------------------------------------------------------------------------
# 6. Predicted vs actual scatter
# ---------------------------------------------------------------------------

def predicted_vs_actual_chart(
    actual: Sequence[float],
    predicted: Sequence[float],
) -> go.Figure:
    """Scatter plot of predicted vs actual values with a diagonal reference line.

    Parameters
    ----------
    actual : array-like
    predicted : array-like

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        actual_arr = np.array(actual)
        predicted_arr = np.array(predicted)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=actual_arr,
                y=predicted_arr,
                mode="markers",
                marker=dict(color="#3498db", opacity=0.5, size=5),
                name="Predictions",
            )
        )

        # Diagonal reference line
        lo = min(actual_arr.min(), predicted_arr.min())
        hi = max(actual_arr.max(), predicted_arr.max())
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(color="red", dash="dash"),
                name="Ideal",
            )
        )

        fig.update_layout(
            title="Predicted vs Actual RUL",
            xaxis_title="Actual RUL",
            yaxis_title="Predicted RUL",
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="Predicted vs Actual (no data)")


# ---------------------------------------------------------------------------
# 7. RUL prediction over cycles
# ---------------------------------------------------------------------------

def rul_prediction_chart(df, unit_id: int) -> go.Figure:
    """Line chart of predicted RUL over cycles for a specific unit.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``unit_id``, ``cycle``, and ``rul`` columns.
    unit_id : int
        Engine unit to plot.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    try:
        unit_df = df[df["unit_id"] == unit_id].sort_values("cycle")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=unit_df["cycle"],
                y=unit_df["rul"],
                mode="lines+markers",
                line=dict(color="#3498db"),
                marker=dict(size=4),
                name="Predicted RUL",
            )
        )

        # Threshold bands
        fig.add_hline(
            y=30,
            line_dash="dash",
            line_color=COLOR_CRITICAL,
            annotation_text="Critical (30)",
            annotation_position="top left",
        )
        fig.add_hline(
            y=90,
            line_dash="dash",
            line_color=COLOR_WATCH,
            annotation_text="Watch (90)",
            annotation_position="top left",
        )

        fig.update_layout(
            title=f"RUL Prediction over Cycles (Unit {unit_id})",
            xaxis_title="Cycle",
            yaxis_title="Remaining Useful Life",
        )
        return fig
    except Exception:
        return go.Figure().update_layout(title="RUL Prediction (no data)")
