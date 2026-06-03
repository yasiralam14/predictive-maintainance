"""AI Reports dashboard page -- generate and view maintenance reports."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def render() -> None:
    """Render the AI Reports page."""
    st.header("AI Maintenance Reports")

    # ------------------------------------------------------------------
    # API key info
    # ------------------------------------------------------------------
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        st.info(
            "Set the `ANTHROPIC_API_KEY` environment variable to generate "
            "AI-powered reports via Claude. Without it, a template-based "
            "fallback report will be generated."
        )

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

    # ------------------------------------------------------------------
    # Generate Report button
    # ------------------------------------------------------------------
    if st.button("Generate Report", type="primary"):
        with st.spinner("Gathering fleet data and generating report..."):
            try:
                from src.report_generator import gather_fleet_data, generate_report, save_report

                fleet_data = gather_fleet_data()
                report_text = generate_report(fleet_data)
                saved_path = save_report(report_text)

                st.success(f"Report saved to `{saved_path}`")
                st.divider()
                st.markdown(report_text)

            except Exception as exc:
                st.error(f"Report generation failed: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # Past reports
    # ------------------------------------------------------------------
    st.subheader("Report History")

    if not REPORTS_DIR.exists():
        st.info("No reports directory found. Generate a report to get started.")
        return

    report_files = sorted(REPORTS_DIR.glob("*.md"), reverse=True)

    if not report_files:
        st.info("No past reports found. Click 'Generate Report' to create one.")
        return

    st.write(f"Found **{len(report_files)}** report(s).")

    for report_file in report_files:
        with st.expander(report_file.name):
            try:
                content = report_file.read_text(encoding="utf-8")
                st.markdown(content)
            except Exception as exc:
                st.warning(f"Could not read {report_file.name}: {exc}")
