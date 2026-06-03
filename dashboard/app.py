"""Equipment Health Monitor -- main Streamlit entry point."""

import sys
from pathlib import Path

# Make the project-level `src` package importable regardless of where
# Streamlit is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Equipment Health Monitor",
    layout="wide",
    page_icon="⚙️",
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Fleet Overview",
        "Unit Drilldown",
        "Predictions",
        "AI Reports",
    ],
)

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------

st.title("Equipment Health Monitor")

try:
    if page == "Fleet Overview":
        from dashboard.pages.fleet_overview import render

        render()

    elif page == "Unit Drilldown":
        from dashboard.pages.unit_drilldown import render

        render()

    elif page == "Predictions":
        from dashboard.pages.predictions import render

        render()

    elif page == "AI Reports":
        from dashboard.pages.ai_reports import render

        render()

except ImportError as exc:
    st.warning(
        f"Page module for **{page}** is not yet available.\n\n"
        f"Import error: `{exc}`"
    )
except Exception as exc:  # noqa: BLE001
    st.error(f"An error occurred while loading the **{page}** page: {exc}")
