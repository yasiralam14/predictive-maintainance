# Predictive Maintenance Dashboard

A machine learning pipeline and interactive dashboard for predicting equipment failure in turbofan engines. Built on the NASA C-MAPSS FD001 dataset, the system trains regression and classification models to estimate Remaining Useful Life (RUL), detects anomalous sensor behavior, clusters engines into operating regimes, and surfaces findings through a Streamlit dashboard with AI-generated maintenance reports.

---

## Problem Statement

Unplanned equipment failure is one of the most expensive problems in industrial operations. In sectors like oil and gas, aviation, and power generation, a single unplanned shutdown can cost hundreds of thousands of dollars per day in lost production, emergency repairs, and cascading damage to downstream systems. Traditional time-based maintenance schedules either replace components too early (wasting usable life) or too late (after degradation has already caused damage).

Predictive maintenance shifts the strategy from calendar-based to condition-based: use sensor data to predict *when* a component will fail and schedule maintenance in the narrow window where intervention is both necessary and cost-effective. This project demonstrates that approach end-to-end, from raw sensor ingestion through actionable maintenance recommendations.

---

## Approach

```
 data/raw/             src/                    src/                  src/
 train_FD001.txt       data_pipeline.py        feature_engineering   models.py
 test_FD001.txt  --->  (Clean, RUL labels, --->  .py               ---> Train
 RUL_FD001.txt         drop constants,         (Rolling stats,       GBR / GBC /
                        Parquet + SQLite)        rate of change,      KMeans
                                                 aggregates,
                                                 correlation
                                                 filter)
                                                                       |
                                                                       v
 dashboard/app.py  <---  src/report_generator.py  <---  models/*.joblib
 (Streamlit)             (Anthropic Claude API         reports/model_metrics.json
  4 pages:                or template fallback)
  - Fleet Overview
  - Unit Drilldown                                 src/anomaly_detection.py
  - Predictions                                    (Rolling Z-score flags)
  - AI Reports
```

**Pipeline stages:**

1. **Data Ingestion** -- Load raw C-MAPSS text files, assign column names, validate.
2. **Cleaning & Target Engineering** -- Drop constant sensors, compute RUL (capped at 125), derive binary failure labels (RUL <= 30).
3. **Feature Engineering** -- Rolling statistics (5-cycle window), rate-of-change signals, cross-sensor aggregates, correlation-based feature selection.
4. **Modeling** -- Train regression (Linear, Random Forest, Gradient Boosting), classification (Logistic, Random Forest, Gradient Boosting), and clustering (K-Means with silhouette selection) models. Split by engine unit to prevent temporal leakage.
5. **Anomaly Detection** -- Rolling Z-score method flags sensor readings that deviate beyond 3 standard deviations.
6. **Dashboard** -- Streamlit app with fleet overview, per-engine drilldown, prediction evaluation, and AI-generated maintenance reports.

See [`docs/methodology.md`](docs/methodology.md) for detailed rationale behind each analytical decision.

---

## Results

| Task | Model | Metric | Value |
|---|---|---|---|
| RUL Regression | Gradient Boosting Regressor | MAE | **12.88 cycles** |
| RUL Regression | Gradient Boosting Regressor | RMSE | **18.16 cycles** |
| RUL Regression | Gradient Boosting Regressor | R-squared | **0.806** |
| Failure Classification | Random Forest Classifier | F1 | **0.871** |
| Failure Classification | Random Forest Classifier | Recall | **0.852** |
| Failure Classification | Random Forest Classifier | AUC-ROC | **0.988** |
| Clustering | K-Means | Optimal k | **2** |
| Clustering | K-Means | Silhouette Score | **0.470** |

Full metrics are written to `reports/model_metrics.json`.

---

## Dashboard

The Streamlit dashboard provides four pages:

- **Fleet Overview** -- KPI cards (total engines, critical/watch/healthy counts), fleet-wide RUL distribution, and sensor heatmaps.
- **Unit Drilldown** -- Select an individual engine to view its sensor time series, RUL trajectory, and anomaly flags.
- **Predictions** -- Model performance evaluation with actual vs. predicted RUL scatter plots, classification confusion matrix, and cluster visualizations.
- **AI Reports** -- Generate natural-language maintenance reports powered by the Anthropic Claude API, with a template-based fallback when no API key is configured.

---

## Setup

### Prerequisites

- Python 3.10+
- (Optional) An [Anthropic API key](https://console.anthropic.com/) for AI-generated reports

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd predictive-maintenance-dashboard

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY (optional)
```

### Running the Pipeline

```bash
# 1. Run the data pipeline (clean raw data, create Parquet + SQLite)
python -m src.data_pipeline

# 2. Run feature engineering
python -m src.feature_engineering

# 3. Train models
python -m src.models

# 4. (Optional) Run anomaly detection standalone
python -m src.anomaly_detection
```

### Launching the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open at `http://localhost:8501`.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Processing | pandas, NumPy, PyArrow |
| Machine Learning | scikit-learn (Gradient Boosting, Random Forest, K-Means, PCA) |
| Dashboard | Streamlit, Plotly |
| Database | SQLite |
| AI Reports | Anthropic Claude API |
| Visualization | Plotly, Matplotlib, Seaborn |
| Testing | pytest |

---

## Project Structure

```
predictive-maintenance-dashboard/
|
|-- dashboard/
|   |-- app.py                    # Streamlit entry point
|   |-- components/
|   |   |-- __init__.py           # Reusable UI components
|   |-- pages/
|       |-- __init__.py
|       |-- fleet_overview.py     # Fleet Overview page
|       |-- unit_drilldown.py     # Unit Drilldown page
|       |-- predictions.py        # Predictions page
|       |-- ai_reports.py         # AI Reports page
|
|-- data/
|   |-- raw/                      # Raw C-MAPSS text files (not tracked in git)
|   |   |-- train_FD001.txt
|   |   |-- test_FD001.txt
|   |   |-- RUL_FD001.txt
|   |-- processed/                # Generated Parquet files and SQLite DB
|   |   |-- train_processed.parquet
|   |   |-- test_processed.parquet
|   |   |-- features.parquet
|   |   |-- equipment.db
|   |-- README.md                 # Data dictionary
|
|-- docs/
|   |-- methodology.md            # Analytical methodology and rationale
|
|-- models/                       # Trained model artifacts (.joblib)
|   |-- rul_regressor.joblib
|   |-- failure_classifier.joblib
|   |-- operating_clusters.joblib
|   |-- feature_scaler.joblib
|
|-- notebooks/                    # Jupyter notebooks for EDA and prototyping
|
|-- reports/
|   |-- figures/                  # Saved plots and visualizations
|   |-- model_metrics.json        # Model evaluation metrics
|   |-- maintenance_report_*.md   # Generated maintenance reports
|
|-- src/
|   |-- __init__.py
|   |-- data_pipeline.py          # ETL: raw data -> clean Parquet + SQLite
|   |-- feature_engineering.py    # Rolling stats, rate of change, selection
|   |-- models.py                 # Regression, classification, clustering
|   |-- anomaly_detection.py      # Rolling Z-score anomaly detection
|   |-- report_generator.py       # AI/template-based report generation
|   |-- db.py                     # SQLite query utilities
|
|-- tests/                        # Unit and integration tests
|
|-- .env.example                  # Environment variable template
|-- .gitignore
|-- requirements.txt
|-- README.md
```

---

## License

The NASA C-MAPSS dataset is in the public domain. See [`data/README.md`](data/README.md) for full attribution.
