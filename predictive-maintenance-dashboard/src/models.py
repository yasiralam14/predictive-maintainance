"""
ML modeling module for predictive maintenance on NASA C-MAPSS turbofan data.

Trains regression (RUL prediction), classification (failure detection),
and clustering (operating-regime discovery) models, then persists the
best artifacts and evaluation metrics.
"""

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ #
#  1. Data splitting                                                  #
# ------------------------------------------------------------------ #

NON_FEATURE_COLS = ["unit_id", "cycle", "rul", "failing"]


def split_by_unit(
    df: pd.DataFrame, train_max_unit: int = 80
) -> tuple:
    """Engine-level train / validation split (NOT random row-level).

    Units 1 … *train_max_unit* go to training; the rest to validation.

    Returns
    -------
    (X_train, y_train_rul, y_train_failing,
     X_val,   y_val_rul,   y_val_failing)
    """
    train_mask = df["unit_id"] <= train_max_unit

    train_df = df[train_mask]
    val_df = df[~train_mask]

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    X_train = train_df[feature_cols]
    y_train_rul = train_df["rul"]
    y_train_failing = train_df["failing"]

    X_val = val_df[feature_cols]
    y_val_rul = val_df["rul"]
    y_val_failing = val_df["failing"]

    return X_train, y_train_rul, y_train_failing, X_val, y_val_rul, y_val_failing


# ------------------------------------------------------------------ #
#  2. Regression                                                      #
# ------------------------------------------------------------------ #


def train_regressors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """Train three regressors and return evaluation metrics.

    Returns
    -------
    dict  –  model_name -> {"model", "mae", "rmse", "r2"}
    """
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200, random_state=42
        ),
    }

    results: dict = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        mae = mean_absolute_error(y_val, preds)
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        r2 = r2_score(y_val, preds)

        results[name] = {
            "model": model,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        }
    return results


# ------------------------------------------------------------------ #
#  3. Classification                                                  #
# ------------------------------------------------------------------ #


def train_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict:
    """Train three classifiers and return evaluation metrics.

    Returns
    -------
    dict  –  model_name -> {"model", "accuracy", "precision", "recall",
                             "f1", "auc_roc", "confusion_matrix"}
    """
    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=5000, solver="lbfgs"
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        ),
        "GradientBoostingClassifier": GradientBoostingClassifier(
            n_estimators=200, random_state=42
        ),
    }

    results: dict = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        proba = model.predict_proba(X_val)[:, 1]

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_val, preds),
            "precision": precision_score(y_val, preds),
            "recall": recall_score(y_val, preds),
            "f1": f1_score(y_val, preds),
            "auc_roc": roc_auc_score(y_val, proba),
            "confusion_matrix": confusion_matrix(y_val, preds),
        }
    return results


# ------------------------------------------------------------------ #
#  4. Clustering                                                      #
# ------------------------------------------------------------------ #


def train_clustering(df: pd.DataFrame) -> dict:
    """Discover operating regimes via KMeans on per-engine mean sensors.

    Returns
    -------
    dict with keys: kmeans, scaler, k, silhouette, inertias, silhouettes,
                    labels, pca_data
    """
    # Aggregate to one row per engine (mean sensor readings)
    sensor_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    engine_means = df.groupby("unit_id")[sensor_cols].mean()

    # Standardise
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(engine_means)

    # Sweep k values
    k_range = [2, 3, 4, 5]
    inertias: list[float] = []
    silhouettes: list[float] = []
    fitted_models: list[KMeans] = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_scaled, labels)))
        fitted_models.append(km)

    # Pick best k by silhouette score
    best_idx = int(np.argmax(silhouettes))
    best_k = k_range[best_idx]
    best_model = fitted_models[best_idx]
    best_score = silhouettes[best_idx]
    best_labels = best_model.predict(X_scaled)

    # PCA for 2-D visualisation
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)

    return {
        "kmeans": best_model,
        "scaler": scaler,
        "k": best_k,
        "silhouette": best_score,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "labels": best_labels,
        "pca_data": pca_data,
    }


# ------------------------------------------------------------------ #
#  5. Persistence helpers                                             #
# ------------------------------------------------------------------ #


def save_models(
    best_regressor,
    best_classifier,
    kmeans_model,
    scaler,
    project_root: Path,
) -> None:
    """Persist trained artefacts to the models/ directory as .joblib files."""
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_regressor, models_dir / "rul_regressor.joblib")
    joblib.dump(best_classifier, models_dir / "failure_classifier.joblib")
    joblib.dump(kmeans_model, models_dir / "operating_clusters.joblib")
    joblib.dump(scaler, models_dir / "feature_scaler.joblib")

    print(f"Models saved to {models_dir}")


def save_metrics(
    reg_results: dict,
    clf_results: dict,
    cluster_results: dict,
    project_root: Path,
) -> None:
    """Write evaluation metrics to reports/model_metrics.json."""
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    today = date.today().isoformat()

    # Identify the best regressor (lowest MAE) and classifier (highest F1)
    best_reg_name = min(reg_results, key=lambda n: reg_results[n]["mae"])
    best_clf_name = max(clf_results, key=lambda n: clf_results[n]["f1"])

    reg = reg_results[best_reg_name]
    clf = clf_results[best_clf_name]

    metrics = {
        "regression": {
            "model": best_reg_name,
            "mae": round(reg["mae"], 4),
            "rmse": round(reg["rmse"], 4),
            "r_squared": round(reg["r2"], 4),
            "train_date": today,
            "n_train_samples": int(reg.get("n_train", 0)),
            "n_val_samples": int(reg.get("n_val", 0)),
        },
        "classification": {
            "model": best_clf_name,
            "accuracy": round(clf["accuracy"], 4),
            "precision": round(clf["precision"], 4),
            "recall": round(clf["recall"], 4),
            "f1": round(clf["f1"], 4),
            "auc_roc": round(clf["auc_roc"], 4),
            "train_date": today,
        },
        "clustering": {
            "model": "KMeans",
            "k": cluster_results["k"],
            "silhouette_score": round(cluster_results["silhouette"], 4),
            "train_date": today,
        },
    }

    out_path = reports_dir / "model_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Metrics saved to {out_path}")


# ------------------------------------------------------------------ #
#  6. Orchestrator                                                    #
# ------------------------------------------------------------------ #


def run_modeling() -> dict:
    """End-to-end pipeline: load data, train, evaluate, persist."""
    project_root = Path(__file__).resolve().parent.parent

    # ---- Load ---------------------------------------------------- #
    features_path = project_root / "data" / "processed" / "features.parquet"
    print(f"Loading features from {features_path} ...")
    df = pd.read_parquet(features_path)
    print(f"  -> {df.shape[0]:,} rows, {df.shape[1]} columns")

    # ---- Split --------------------------------------------------- #
    X_train, y_train_rul, y_train_failing, X_val, y_val_rul, y_val_failing = (
        split_by_unit(df)
    )
    print(
        f"  -> Train: {X_train.shape[0]:,} rows | "
        f"Val: {X_val.shape[0]:,} rows"
    )

    # ---- Regression ---------------------------------------------- #
    print("\n--- RUL Regression ---")
    reg_results = train_regressors(X_train, y_train_rul, X_val, y_val_rul)
    for name, r in reg_results.items():
        print(f"  {name:35s}  MAE={r['mae']:.2f}  RMSE={r['rmse']:.2f}  R2={r['r2']:.4f}")
        # Attach sample counts for metrics JSON
        r["n_train"] = X_train.shape[0]
        r["n_val"] = X_val.shape[0]

    # ---- Classification ------------------------------------------ #
    print("\n--- Failure Classification ---")
    clf_results = train_classifiers(
        X_train, y_train_failing, X_val, y_val_failing
    )
    for name, c in clf_results.items():
        print(
            f"  {name:35s}  Acc={c['accuracy']:.4f}  "
            f"Prec={c['precision']:.4f}  Rec={c['recall']:.4f}  "
            f"F1={c['f1']:.4f}  AUC={c['auc_roc']:.4f}"
        )

    # ---- Clustering ---------------------------------------------- #
    print("\n--- Operating-Regime Clustering ---")
    cluster_results = train_clustering(df)
    print(
        f"  Best k={cluster_results['k']}  "
        f"Silhouette={cluster_results['silhouette']:.4f}"
    )

    # ---- Best models --------------------------------------------- #
    best_reg_name = min(reg_results, key=lambda n: reg_results[n]["mae"])
    best_clf_name = max(clf_results, key=lambda n: clf_results[n]["f1"])

    print(f"\nBest regressor:  {best_reg_name}")
    print(f"Best classifier: {best_clf_name}")

    # ---- Save ---------------------------------------------------- #
    save_models(
        best_regressor=reg_results[best_reg_name]["model"],
        best_classifier=clf_results[best_clf_name]["model"],
        kmeans_model=cluster_results["kmeans"],
        scaler=cluster_results["scaler"],
        project_root=project_root,
    )
    save_metrics(reg_results, clf_results, cluster_results, project_root)

    return {
        "regression": reg_results,
        "classification": clf_results,
        "clustering": cluster_results,
        "best_regressor": best_reg_name,
        "best_classifier": best_clf_name,
    }


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    run_modeling()
