"""Tests for model training outputs and quality thresholds."""

import json
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "reports" / "model_metrics.json"
MODELS_DIR = PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def model_metrics():
    if not METRICS_PATH.exists():
        pytest.skip(f"Metrics file not found: {METRICS_PATH}")
    with open(METRICS_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_regressor_mae_below_threshold(model_metrics):
    """Best regressor MAE should be below 25 cycles."""
    mae = model_metrics["regression"]["mae"]
    assert mae < 25, f"Regressor MAE is {mae}, expected < 25"


def test_classifier_recall_above_threshold(model_metrics):
    """Best classifier recall should exceed 0.80 (catching failures matters most)."""
    recall = model_metrics["classification"]["recall"]
    assert recall > 0.80, f"Classifier recall is {recall}, expected > 0.80"


def test_model_files_exist():
    """All four expected .joblib artefacts should be present in models/."""
    expected_files = [
        "rul_regressor.joblib",
        "failure_classifier.joblib",
        "operating_clusters.joblib",
        "feature_scaler.joblib",
    ]
    if not MODELS_DIR.exists():
        pytest.skip(f"Models directory not found: {MODELS_DIR}")

    missing = [f for f in expected_files if not (MODELS_DIR / f).exists()]
    assert missing == [], f"Missing model files: {missing}"


def test_metrics_file_structure(model_metrics):
    """model_metrics.json must contain all required top-level and nested keys."""
    # Top-level sections
    for section in ("regression", "classification", "clustering"):
        assert section in model_metrics, f"Missing top-level key: '{section}'"

    # Regression keys
    for key in ("model", "mae", "rmse", "r_squared", "train_date"):
        assert key in model_metrics["regression"], (
            f"Missing regression key: '{key}'"
        )

    # Classification keys
    for key in ("model", "accuracy", "precision", "recall", "f1", "auc_roc", "train_date"):
        assert key in model_metrics["classification"], (
            f"Missing classification key: '{key}'"
        )

    # Clustering keys
    for key in ("model", "k", "silhouette_score", "train_date"):
        assert key in model_metrics["clustering"], (
            f"Missing clustering key: '{key}'"
        )
