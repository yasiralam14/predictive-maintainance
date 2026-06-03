"""Sidebar filter components for the predictive maintenance dashboard.

Each function renders a Streamlit widget and returns the user's selection.
"""

from __future__ import annotations

from typing import List

import streamlit as st


def unit_selector(units: list) -> int:
    """Dropdown to select an engine unit ID.

    Parameters
    ----------
    units : list
        Available unit IDs.

    Returns
    -------
    int
        The selected unit ID.
    """
    try:
        selected = st.sidebar.selectbox(
            "Select Engine Unit",
            options=sorted(units),
            index=0,
        )
        return int(selected)
    except Exception:
        st.sidebar.warning("No engine units available.")
        return units[0] if units else 1


def sensor_selector(sensors: list) -> List[str]:
    """Multi-select widget for sensor columns.

    Parameters
    ----------
    sensors : list
        Available sensor column names.

    Returns
    -------
    list of str
        Selected sensor column names.
    """
    try:
        default = sensors[:3] if len(sensors) >= 3 else sensors
        selected = st.sidebar.multiselect(
            "Select Sensors",
            options=sensors,
            default=default,
        )
        return selected if selected else sensors[:1]
    except Exception:
        st.sidebar.warning("No sensors available.")
        return sensors[:1] if sensors else []


def health_filter() -> List[str]:
    """Checkbox filter for health status categories.

    Returns
    -------
    list of str
        List of selected health categories, e.g. ``['Healthy', 'Watch', 'Critical']``.
    """
    st.sidebar.markdown("**Health Status Filter**")

    selected: List[str] = []

    if st.sidebar.checkbox("Healthy", value=True):
        selected.append("Healthy")
    if st.sidebar.checkbox("Watch", value=True):
        selected.append("Watch")
    if st.sidebar.checkbox("Critical", value=True):
        selected.append("Critical")

    if not selected:
        st.sidebar.info("No status selected -- showing all units.")
        return ["Healthy", "Watch", "Critical"]

    return selected
