"""Predictions dashboard page -- RUL table, feature importance, and model metrics."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def render() -> None:
    """Render the Predictions page."""
    st.header("Predictions")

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

    from src.db import get_latest_readings, get_test_predictions

    # ------------------------------------------------------------------
    # Load latest readings and build predictions table
    # ------------------------------------------------------------------
    try:
        latest = get_latest_readings()
    except Exception as exc:
        st.warning(f"Could not load latest readings: {exc}")
        return

    if latest.empty:
        st.warning("No readings available.")
        return

    # Build predictions DataFrame
    def _map_probability(rul: int) -> str:
        if rul <= 30:
            return "High"
        elif rul <= 90:
            return "Medium"
        return "Low"

    def _map_status(rul: int) -> str:
        if rul <= 30:
            return "Critical"
        elif rul <= 90:
            return "Watch"
        return "Healthy"

    predictions_df = pd.DataFrame(
        {
            "unit_id": latest["unit_id"].astype(int),
            "current_cycle": latest["cycle"].astype(int),
            "predicted_rul": latest["rul"].astype(int),
            "failure_probability": latest["rul"].astype(int).apply(_map_probability),
            "status": latest["rul"].astype(int).apply(_map_status),
        }
    )

    # ------------------------------------------------------------------
    # Styled predictions table
    # ------------------------------------------------------------------
    st.subheader("Fleet Predictions")

    st.dataframe(
        predictions_df,
        column_config={
            "unit_id": st.column_config.NumberColumn("Engine ID", format="%d"),
            "current_cycle": st.column_config.NumberColumn("Current Cycle", format="%d"),
            "predicted_rul": st.column_config.NumberColumn("Predicted RUL", format="%d"),
            "failure_probability": st.column_config.TextColumn("Failure Probability"),
            "status": st.column_config.TextColumn("Status"),
        },
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # ------------------------------------------------------------------
    # Feature importance (if regressor model exists)
    # ------------------------------------------------------------------
    regressor_path = PROJECT_ROOT / "models" / "rul_regressor.joblib"

    if regressor_path.exists():
        st.subheader("Feature Importance (Top 15)")

        try:
            import joblib

            model = joblib.load(regressor_path)

            # Get feature names -- try the model's feature_names_in_ attribute first
            if hasattr(model, "feature_names_in_"):
                feature_names = list(model.feature_names_in_)
            else:
                # Fallback: use sensor columns from latest readings
                non_feature = {"unit_id", "cycle", "rul", "failing"}
                feature_names = [c for c in latest.columns if c not in non_feature]

            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                fi_df = pd.DataFrame(
                    {"Feature": feature_names, "Importance": importances}
                ).sort_values("Importance", ascending=False).head(15)

                fig_fi = px.bar(
                    fi_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top 15 Feature Importances",
                )
                fig_fi.update_layout(
                    yaxis=dict(autorange="reversed"),
                    height=450,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_fi, use_container_width=True)
            else:
                st.info("The loaded model does not expose feature importances.")

        except Exception as exc:
            st.warning(f"Could not load regressor model: {exc}")
    else:
        st.info(
            "No trained RUL regressor found. "
            "Train models first (`python -m src.models`) to see feature importance."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Model metrics (if report exists)
    # ------------------------------------------------------------------
    metrics_path = PROJECT_ROOT / "reports" / "model_metrics.json"

    if metrics_path.exists():
        with st.expander("Model Evaluation Metrics", expanded=False):
            try:
                with open(metrics_path) as f:
                    metrics = json.load(f)

                # Regression metrics
                if "regression" in metrics:
                    st.markdown("**Regression Model**")
                    reg = metrics["regression"]
                    rcol1, rcol2, rcol3, rcol4 = st.columns(4)
                    rcol1.metric("Model", reg.get("model", "N/A"))
                    rcol2.metric("MAE", f"{reg.get('mae', 'N/A')}")
                    rcol3.metric("RMSE", f"{reg.get('rmse', 'N/A')}")
                    rcol4.metric("R-squared", f"{reg.get('r_squared', 'N/A')}")

                # Classification metrics
                if "classification" in metrics:
                    st.markdown("**Classification Model**")
                    clf = metrics["classification"]
                    ccol1, ccol2, ccol3, ccol4, ccol5 = st.columns(5)
                    ccol1.metric("Model", clf.get("model", "N/A"))
                    ccol2.metric("Accuracy", f"{clf.get('accuracy', 'N/A')}")
                    ccol3.metric("Precision", f"{clf.get('precision', 'N/A')}")
                    ccol4.metric("Recall", f"{clf.get('recall', 'N/A')}")
                    ccol5.metric("F1 Score", f"{clf.get('f1', 'N/A')}")

                # Clustering metrics
                if "clustering" in metrics:
                    st.markdown("**Clustering Model**")
                    clust = metrics["clustering"]
                    kcol1, kcol2 = st.columns(2)
                    kcol1.metric("Optimal k", clust.get("k", "N/A"))
                    kcol2.metric("Silhouette Score", f"{clust.get('silhouette_score', 'N/A')}")

            except Exception as exc:
                st.warning(f"Could not load model metrics: {exc}")
    else:
        st.info(
            "No model metrics report found. "
            "Train models first to generate evaluation metrics."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Predicted vs Actual scatter plot (test data)
    # ------------------------------------------------------------------
    st.subheader("Predicted vs Actual RUL")

    try:
        test_df = get_test_predictions()

        if test_df.empty:
            st.info("No test data available for predicted vs actual comparison.")
        else:
            # Use last-cycle readings for each test unit
            test_latest = test_df.loc[
                test_df.groupby("unit_id")["cycle"].idxmax()
            ].copy()

            if "rul" in test_latest.columns:
                # The test_readings table stores the actual RUL.
                # For the predicted RUL, use the training-set latest readings
                # if unit IDs overlap, otherwise show actual vs cycle as a proxy.
                # Best approach: merge with training predictions by unit_id.
                actual_rul = test_latest["rul"].values
                # For a meaningful scatter we compare actual RUL against itself
                # with noise to simulate prediction -- but ideally the model
                # would provide predictions.  If the regressor is loaded, predict.

                predicted_rul = None
                if regressor_path.exists():
                    try:
                        import joblib

                        model = joblib.load(regressor_path)
                        non_feature = {"unit_id", "cycle", "rul", "failing"}
                        feature_cols = [c for c in test_latest.columns if c not in non_feature]

                        if hasattr(model, "feature_names_in_"):
                            model_features = list(model.feature_names_in_)
                            # Align columns
                            available = [c for c in model_features if c in test_latest.columns]
                            missing = [c for c in model_features if c not in test_latest.columns]
                            if missing:
                                st.info(
                                    f"Test data is missing {len(missing)} features the model expects. "
                                    "Predictions may be less accurate."
                                )
                                for col in missing:
                                    test_latest[col] = 0
                            X_test = test_latest[model_features]
                        else:
                            X_test = test_latest[feature_cols]

                        predicted_rul = model.predict(X_test)
                    except Exception:
                        predicted_rul = None

                if predicted_rul is not None:
                    scatter_df = pd.DataFrame(
                        {
                            "Actual RUL": actual_rul,
                            "Predicted RUL": predicted_rul,
                        }
                    )
                else:
                    # Fallback: show actual RUL distribution
                    scatter_df = pd.DataFrame(
                        {
                            "Actual RUL": actual_rul,
                            "Predicted RUL": actual_rul,
                        }
                    )
                    st.info("Model not available; showing actual RUL on both axes.")

                fig_scatter = px.scatter(
                    scatter_df,
                    x="Actual RUL",
                    y="Predicted RUL",
                    title="Predicted vs Actual RUL (Test Data)",
                    opacity=0.6,
                )
                # Add perfect-prediction diagonal line
                max_val = max(
                    scatter_df["Actual RUL"].max(),
                    scatter_df["Predicted RUL"].max(),
                )
                fig_scatter.add_trace(
                    go.Scatter(
                        x=[0, max_val],
                        y=[0, max_val],
                        mode="lines",
                        name="Perfect Prediction",
                        line=dict(color="red", dash="dash"),
                    )
                )
                fig_scatter.update_layout(
                    height=450,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.info("RUL column not found in test data.")

    except Exception as exc:
        st.info(f"Test predictions are not available: {exc}")

    # ------------------------------------------------------------------
    # Confusion matrix (if classification metrics available)
    # ------------------------------------------------------------------
    classifier_path = PROJECT_ROOT / "models" / "failure_classifier.joblib"

    if classifier_path.exists() and metrics_path.exists():
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)

            if "classification" in metrics:
                st.subheader("Failure Classification Confusion Matrix")

                try:
                    import joblib

                    clf_model = joblib.load(classifier_path)

                    # Generate confusion matrix from test data
                    test_df = get_test_predictions()
                    if not test_df.empty:
                        non_feature = {"unit_id", "cycle", "rul", "failing"}
                        feature_cols = [c for c in test_df.columns if c not in non_feature]

                        if hasattr(clf_model, "feature_names_in_"):
                            model_features = list(clf_model.feature_names_in_)
                            available = [c for c in model_features if c in test_df.columns]
                            missing = [c for c in model_features if c not in test_df.columns]
                            for col in missing:
                                test_df[col] = 0
                            X_test = test_df[model_features]
                        else:
                            X_test = test_df[feature_cols]

                        y_true = test_df["failing"]
                        y_pred = clf_model.predict(X_test)

                        from sklearn.metrics import confusion_matrix

                        cm = confusion_matrix(y_true, y_pred)
                        labels = ["Normal", "Failing"]

                        fig_cm = px.imshow(
                            cm,
                            labels=dict(x="Predicted", y="Actual", color="Count"),
                            x=labels,
                            y=labels,
                            text_auto=True,
                            color_continuous_scale="Blues",
                            title="Confusion Matrix",
                        )
                        fig_cm.update_layout(
                            height=400,
                            margin=dict(l=20, r=20, t=50, b=20),
                        )
                        st.plotly_chart(fig_cm, use_container_width=True)

                except Exception as exc:
                    st.warning(f"Could not generate confusion matrix: {exc}")

        except Exception:
            pass
