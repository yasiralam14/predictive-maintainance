# Predictive Maintenance & Anomaly Detection Dashboard

## Project Overview

Build an end-to-end industrial equipment predictive maintenance system that ingests sensor data, performs exploratory analysis, trains ML models (regression, classification, clustering), surfaces predictions in an interactive dashboard, and auto-generates natural language maintenance reports using a generative AI API.

**Target role context:** This project is designed as a portfolio piece for an AI Analyst position at Strike (oilfield services). Every component maps to a specific JD requirement. The project should demonstrate analytical rigor, ML fundamentals, business translation, and GenAI integration -- not research novelty.

---

## Repository Structure

```
predictive-maintenance-dashboard/
├── README.md                      # Project overview, setup, results summary
├── requirements.txt               # Python dependencies
├── .env.example                   # Template for API keys
├── .gitignore
├── data/
│   ├── raw/                       # Original downloaded dataset (gitignored)
│   ├── processed/                 # Cleaned, feature-engineered data
│   └── README.md                  # Data dictionary and source documentation
├── notebooks/
│   ├── 01_data_ingestion.ipynb    # Download, load, initial inspection
│   ├── 02_eda.ipynb               # Exploratory data analysis
│   ├── 03_feature_engineering.ipynb# Feature creation and selection
│   ├── 04_modeling.ipynb          # Train and evaluate models
│   └── 05_model_monitoring.ipynb  # Drift detection and performance tracking
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py           # ETL: load, clean, transform, save
│   ├── feature_engineering.py     # Feature creation functions
│   ├── models.py                  # Model training and evaluation
│   ├── anomaly_detection.py       # Statistical anomaly detection
│   ├── report_generator.py        # GenAI-powered report generation
│   └── db.py                      # SQLite read/write utilities
├── dashboard/
│   ├── app.py                     # Streamlit dashboard entry point
│   ├── pages/
│   │   ├── fleet_overview.py      # Fleet-level health summary
│   │   ├── unit_drilldown.py      # Individual unit sensor trends
│   │   ├── predictions.py         # RUL predictions and alerts
│   │   └── reports.py             # AI-generated maintenance reports
│   └── components/
│       ├── charts.py              # Reusable chart functions
│       └── filters.py             # Sidebar filters
├── models/                        # Saved model artifacts (.joblib)
├── reports/                       # Generated maintenance reports (.md)
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_features.py
│   └── test_models.py
└── docs/
    └── methodology.md             # Modeling decisions and evaluation approach
```

---

## Dataset

**Primary:** NASA Turbofan Engine Degradation Simulation (C-MAPSS)

- **Source:** https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data
- **Alternative Kaggle mirror:** https://www.kaggle.com/datasets/behrad3d/nasa-cmaps
- **Files:** `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` (start with FD001, the simplest subset -- single operating condition, single fault mode)
- **Size:** ~26K rows (train), ~100 engine units
- **License:** Public domain (NASA)

### Data Schema

Each row is one operational cycle for one engine unit:

| Column | Name | Description |
|--------|------|-------------|
| 0 | `unit_id` | Engine unit number (1-100 in train) |
| 1 | `cycle` | Time index (operational cycle number) |
| 2 | `op_setting_1` | Operational setting 1 |
| 3 | `op_setting_2` | Operational setting 2 |
| 4 | `op_setting_3` | Operational setting 3 |
| 5-25 | `sensor_1` ... `sensor_21` | 21 sensor measurements |

The training data runs each engine from healthy to failure. The test data is truncated at some point before failure. `RUL_FD001.txt` has the true remaining cycles for each test engine.

### Column Names to Assign

The raw files have no headers. Assign these:

```python
columns = ['unit_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
          [f'sensor_{i}' for i in range(1, 22)]
```

---

## Phase 1: Data Ingestion and Cleaning

**File:** `src/data_pipeline.py` + `notebooks/01_data_ingestion.ipynb`

### Steps

1. **Download the dataset.** If the NASA link is not directly downloadable as flat files, use the Kaggle mirror. Place raw files in `data/raw/`.

2. **Load into pandas.** The files are whitespace-delimited with no header row.
   ```python
   df = pd.read_csv('data/raw/train_FD001.txt', sep=r'\s+', header=None)
   df.columns = columns  # from schema above
   ```

3. **Initial inspection.** In the notebook, document:
   - Shape, dtypes, null counts
   - Number of unique engine units
   - Cycle length distribution per unit (min, max, mean)
   - Quick `.describe()` summary

4. **Cleaning rules:**
   - Drop columns with zero or near-zero variance (sensors that never change). Identify them with `df.std() < 0.001`. Typically `sensor_1`, `sensor_5`, `sensor_6`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19` are constant in FD001. Verify before dropping.
   - Check for nulls -- C-MAPSS is clean, but verify and document.
   - Cast `unit_id` and `cycle` to int.
   - Sort by `unit_id`, `cycle`.

5. **Create the RUL target variable.** For each engine unit in the training set, RUL at any cycle = (max_cycle_for_that_unit - current_cycle).
   ```python
   max_cycles = df.groupby('unit_id')['cycle'].max().reset_index()
   max_cycles.columns = ['unit_id', 'max_cycle']
   df = df.merge(max_cycles, on='unit_id')
   df['rul'] = df['max_cycle'] - df['cycle']
   df.drop('max_cycle', axis=1, inplace=True)
   ```

6. **Cap RUL at 125 cycles.** This is standard practice -- early in an engine's life, predicting exact RUL is meaningless. Cap it:
   ```python
   df['rul'] = df['rul'].clip(upper=125)
   ```

7. **Create binary label for classification.** `failing = 1` if RUL <= 30 cycles, else 0. The 30-cycle threshold represents "needs maintenance soon."
   ```python
   df['failing'] = (df['rul'] <= 30).astype(int)
   ```

8. **Save processed data.**
   ```python
   df.to_parquet('data/processed/train_processed.parquet', index=False)
   ```

9. **Store in SQLite** for dashboard queries:
   ```python
   import sqlite3
   conn = sqlite3.connect('data/processed/equipment.db')
   df.to_sql('sensor_readings', conn, if_exists='replace', index=False)
   ```

### Validation Checks

After this phase, assert:
- No null values in any column
- `rul` column exists and ranges from 0 to 125
- `failing` column is binary (0 or 1)
- Number of unique `unit_id` values matches expected count (100 for FD001 train)
- All sensor columns that remain have non-zero variance

---

## Phase 2: Exploratory Data Analysis

**File:** `notebooks/02_eda.ipynb`

This notebook is a key deliverable. It demonstrates analytical thinking, not just code. Each section should have a markdown cell explaining what you're looking for and what you found.

### Required Analyses

#### 2.1 Engine Lifetime Distribution
- Histogram of total cycles per engine unit.
- Key question: "How long do engines typically last? Is there high variance?"
- Use matplotlib, label axes, add mean/median lines.

#### 2.2 Sensor Trends Over Engine Life
- For each retained sensor, plot overlaid degradation curves for 5-10 sample engines (x-axis = cycle, y-axis = sensor value).
- Key question: "Which sensors show clear degradation trends as engines approach failure?"
- Identify the most informative sensors visually. Expect `sensor_2`, `sensor_3`, `sensor_4`, `sensor_7`, `sensor_8`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21` to show trends.

#### 2.3 Correlation Analysis
- Heatmap of sensor-to-sensor correlations using `seaborn.heatmap`.
- Heatmap of sensor-to-RUL correlations (single row/bar chart).
- Key question: "Which sensors correlate most strongly with remaining useful life?"

#### 2.4 Statistical Anomaly Detection
- For each informative sensor, compute rolling mean and rolling std (window=5 cycles).
- Flag data points where value exceeds `mean +/- 3*std` (z-score method).
- Visualize anomalies on a time series plot for 2-3 example engines.
- Key question: "Do anomalies cluster near end-of-life?"

#### 2.5 Class Balance
- Bar chart of `failing` (0 vs 1) class distribution.
- Document the imbalance ratio. This informs modeling decisions.

#### 2.6 Operating Conditions
- Scatter plot of `op_setting_1` vs `op_setting_2`, colored by `op_setting_3`.
- For FD001 this should show a single operating regime. Document this -- it's relevant context.

### EDA Notebook Standards

- Every chart must have: title, axis labels, legend (if multiple series).
- Use `plt.style.use('seaborn-v0_8-whitegrid')` or similar clean style.
- Markdown cell before each analysis: what you're investigating and why.
- Markdown cell after each analysis: what you found and what it means for modeling.
- Save key figures to `reports/figures/` as PNGs for use in the dashboard and README.

---

## Phase 3: Feature Engineering

**File:** `src/feature_engineering.py` + `notebooks/03_feature_engineering.ipynb`

### Features to Create

For each sensor column retained after Phase 1, compute these over a rolling window of the last `w` cycles (use `w=5` as default, make it configurable):

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `{sensor}_rolling_mean_{w}` | Rolling mean over last w cycles | Smoothed trend |
| `{sensor}_rolling_std_{w}` | Rolling std over last w cycles | Volatility / instability |
| `{sensor}_rate_of_change` | `diff(1)` of the sensor | Speed of degradation |
| `{sensor}_rolling_max_{w}` | Rolling max over last w cycles | Peak stress indicator |
| `{sensor}_rolling_min_{w}` | Rolling min over last w cycles | Minimum operating threshold |

Additional features:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `cycle_normalized` | `cycle / max_cycle_in_training_set` | Normalized time index |
| `sensor_avg_all` | Mean of all retained sensors at each row | Aggregate health indicator |
| `sensor_std_all` | Std of all retained sensors at each row | Cross-sensor agreement |

### Implementation Rules

- All feature functions must be pure: take a DataFrame, return a DataFrame. No side effects.
- Handle the first `w-1` rows per engine unit (where rolling window is incomplete) by using `min_periods=1`.
- Group by `unit_id` before computing rolling features to avoid cross-engine contamination.
- Drop the raw `op_setting_3` if it has zero variance (common in FD001).

### Feature Selection

After creating all features, compute correlation with `rul`. Drop features with `|correlation| < 0.05`. Document which features survived and why in the notebook.

### Output

Save the feature-engineered dataset:
```python
df_features.to_parquet('data/processed/features.parquet', index=False)
```

---

## Phase 4: Modeling

**File:** `src/models.py` + `notebooks/04_modeling.ipynb`

Train three types of models to demonstrate breadth across ML fundamentals.

### 4.1 Regression: Remaining Useful Life Prediction

**Goal:** Predict the continuous `rul` value.

**Models to train:**
1. **Linear Regression** -- baseline
2. **Random Forest Regressor** -- handles nonlinearity
3. **Gradient Boosting Regressor** (scikit-learn `GradientBoostingRegressor` or `HistGradientBoostingRegressor`) -- best expected performer

**Train/test split:** Use engines 1-80 for training, engines 81-100 for validation. Do NOT use random row-level splitting -- that leaks future information from the same engine into the training set.

```python
train_units = df_features[df_features['unit_id'] <= 80]
val_units = df_features[df_features['unit_id'].between(81, 100)]

X_train = train_units.drop(['unit_id', 'cycle', 'rul', 'failing'], axis=1)
y_train = train_units['rul']
X_val = val_units.drop(['unit_id', 'cycle', 'rul', 'failing'], axis=1)
y_val = val_units['rul']
```

**Metrics to report:**
| Metric | What it measures |
|--------|-----------------|
| MAE | Average prediction error in cycles |
| RMSE | Penalizes large errors more |
| R-squared | Variance explained |

**Visualization:** For the best model, plot predicted vs actual RUL for 5 validation engines (x-axis = cycle, y-axis = RUL, two lines: actual and predicted).

### 4.2 Classification: Failure Prediction

**Goal:** Predict binary `failing` label (will this engine fail within 30 cycles?).

**Models to train:**
1. **Logistic Regression** -- baseline
2. **Random Forest Classifier**
3. **Gradient Boosting Classifier**

**Handle class imbalance:** Use `class_weight='balanced'` parameter or SMOTE on training set only (never on validation).

**Metrics to report:**
| Metric | What it measures |
|--------|-----------------|
| Accuracy | Overall correctness |
| Precision | Of predicted failures, how many are real |
| Recall | Of real failures, how many did we catch |
| F1 Score | Harmonic mean of precision and recall |
| AUC-ROC | Ranking quality |
| Confusion Matrix | Visualized as heatmap |

**Key insight to document:** In maintenance, recall matters more than precision. Missing a real failure (false negative) is worse than a false alarm. Discuss this tradeoff in the notebook.

### 4.3 Clustering: Operating Regime Discovery

**Goal:** Discover natural groupings in engine operating behavior.

**Method:**
1. Take a snapshot of each engine: use the mean sensor values across its full lifetime.
2. Standardize features with `StandardScaler`.
3. Run K-Means with k = 2, 3, 4, 5.
4. Use the elbow method (inertia plot) and silhouette score to pick optimal k.
5. Visualize clusters using PCA (reduce to 2D) with cluster coloring.

**Document:** What do the clusters represent? Do they correlate with engine lifetime? (e.g., "Cluster 1 engines tend to last longer -- they may represent a different operating profile.")

### Model Persistence

Save trained models:
```python
import joblib
joblib.dump(best_regressor, 'models/rul_regressor.joblib')
joblib.dump(best_classifier, 'models/failure_classifier.joblib')
joblib.dump(kmeans, 'models/operating_clusters.joblib')
joblib.dump(scaler, 'models/feature_scaler.joblib')
```

### Results Summary Table

Create a markdown summary in the notebook:

```markdown
| Model | Task | MAE/F1/Silhouette | RMSE/AUC/k |
|-------|------|-------------------|------------|
| Linear Regression | RUL | ... | ... |
| Random Forest Reg | RUL | ... | ... |
| Gradient Boosting Reg | RUL | ... | ... |
| Logistic Regression | Failure | ... | ... |
| Random Forest Clf | Failure | ... | ... |
| Gradient Boosting Clf | Failure | ... | ... |
| K-Means | Clustering | ... | k=... |
```

---

## Phase 5: Model Monitoring

**File:** `notebooks/05_model_monitoring.ipynb`

Demonstrate awareness of model lifecycle management.

### 5.1 Simulated Drift Detection

1. Split validation engines into two halves chronologically (first 10 vs last 10).
2. Train the best regression model on training data.
3. Evaluate on each validation half separately.
4. Compare metrics between halves. If performance degrades on the second half, that simulates distribution drift.
5. Visualize: bar chart comparing MAE/RMSE across the two halves.

### 5.2 Feature Importance Drift

1. Compute feature importances from the trained Random Forest or Gradient Boosting model.
2. Retrain on a subset (first 60 engines) and compare feature importances.
3. Plot both side by side. If the ranking changes substantially, that indicates instability.

### 5.3 Monitoring Dashboard Metrics

Define and save the following metrics to a JSON file (`reports/model_metrics.json`) for the dashboard to consume:

```json
{
  "regression": {
    "model": "GradientBoostingRegressor",
    "mae": 0.0,
    "rmse": 0.0,
    "r_squared": 0.0,
    "train_date": "2026-06-03",
    "n_train_samples": 0,
    "n_val_samples": 0
  },
  "classification": {
    "model": "GradientBoostingClassifier",
    "accuracy": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "auc_roc": 0.0,
    "train_date": "2026-06-03"
  },
  "clustering": {
    "model": "KMeans",
    "k": 0,
    "silhouette_score": 0.0,
    "train_date": "2026-06-03"
  }
}
```

---

## Phase 6: Interactive Dashboard

**File:** `dashboard/app.py` and `dashboard/pages/*.py`

**Framework:** Streamlit

### Page 1: Fleet Overview (`fleet_overview.py`)

- **KPI cards** at the top: total engines, engines in "failing" state, average predicted RUL, number of anomalies detected.
- **Health distribution chart:** Horizontal bar chart grouping engines into categories: "Healthy (RUL > 90)", "Watch (RUL 31-90)", "Critical (RUL <= 30)".
- **Cluster composition:** Pie chart showing engine distribution across K-Means clusters.
- Data source: SQLite database via `src/db.py`.

### Page 2: Unit Drilldown (`unit_drilldown.py`)

- **Sidebar selector:** Dropdown to pick an engine unit by ID.
- **Sensor time series:** Multi-line chart showing all retained sensor values over the engine's lifecycle. Allow toggling sensors on/off.
- **Rolling statistics overlay:** Option to overlay rolling mean +/- 2*std bands.
- **Anomaly markers:** Red dots on cycles where anomalies were detected.
- **Key stats card:** Current cycle, predicted RUL, predicted failure probability, cluster assignment.

### Page 3: Predictions (`predictions.py`)

- **RUL prediction table:** Sortable table of all engines with columns: unit_id, current_cycle, predicted_rul, failure_probability, status (color-coded: green/yellow/red).
- **Predicted vs Actual RUL chart:** For validation engines, scatter plot of predicted vs actual RUL with a diagonal reference line.
- **Feature importance chart:** Horizontal bar chart of top 15 features from the best model.
- **Confusion matrix:** Heatmap for the classification model.

### Page 4: AI Reports (`reports.py`)

- **Generate button:** User clicks to generate a natural language maintenance report for the current fleet state.
- **Report display:** Rendered markdown showing the AI-generated report.
- **History:** List of previously generated reports (saved to `reports/` directory) with timestamps.

### Dashboard Styling

- Use `st.set_page_config(page_title="Equipment Health Monitor", layout="wide")`.
- Color scheme: use red/yellow/green for health status consistently.
- All charts via `plotly.express` for interactivity (hover tooltips, zoom).

---

## Phase 7: Generative AI Report Generator

**File:** `src/report_generator.py`

### Integration

Use the Anthropic Python SDK (`anthropic` package) to call Claude API. Alternatively, use OpenAI if preferred.

### Report Generation Logic

1. **Gather current state:**
   - Query SQLite for latest cycle data per engine.
   - Load model predictions (RUL, failure probability).
   - Identify engines with anomalies.
   - Get cluster assignments.

2. **Build a structured prompt:**

```python
def build_report_prompt(fleet_summary: dict) -> str:
    return f"""You are an industrial equipment maintenance analyst. Generate a concise maintenance report based on the following fleet data.

Fleet Status:
- Total engines monitored: {fleet_summary['total_engines']}
- Engines in critical state (RUL <= 30): {fleet_summary['critical_count']}
- Engines in watch state (RUL 31-90): {fleet_summary['watch_count']}
- Engines healthy (RUL > 90): {fleet_summary['healthy_count']}

Critical Engines (immediate attention needed):
{fleet_summary['critical_details']}

Recent Anomalies:
{fleet_summary['anomaly_details']}

Generate a maintenance report with these sections:
1. Executive Summary (2-3 sentences)
2. Critical Alerts (list each critical engine with predicted RUL and recommended action)
3. Watch List (engines approaching maintenance window)
4. Anomaly Analysis (what the anomalies suggest)
5. Recommended Actions (prioritized list)

Use clear, direct language suitable for a maintenance manager. Include specific unit IDs and predicted timelines."""
```

3. **Call the API:**

```python
import anthropic

def generate_report(fleet_summary: dict) -> str:
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": build_report_prompt(fleet_summary)}
        ]
    )
    return message.content[0].text
```

4. **Save the report:**
   ```python
   from datetime import datetime

   def save_report(report_text: str) -> str:
       timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
       path = f"reports/maintenance_report_{timestamp}.md"
       with open(path, "w") as f:
           f.write(f"# Maintenance Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
           f.write(report_text)
       return path
   ```

### Fallback

If no API key is configured, the dashboard should show a message: "Set ANTHROPIC_API_KEY in .env to enable AI-generated reports" and display a template-based report using string formatting (no LLM) as a fallback.

---

## Phase 8: Testing

**File:** `tests/`

Use `pytest`. Minimum required tests:

### `test_data_pipeline.py`
```python
def test_load_raw_data_has_correct_columns():
    """Loaded DataFrame should have 26 columns with correct names."""

def test_rul_column_range():
    """RUL should be between 0 and 125 after capping."""

def test_no_nulls_after_cleaning():
    """Processed data should have zero null values."""

def test_failing_label_is_binary():
    """failing column should only contain 0 and 1."""

def test_constant_sensors_removed():
    """Sensors with near-zero variance should be dropped."""
```

### `test_features.py`
```python
def test_rolling_features_no_cross_engine_leak():
    """Rolling features for unit 1 should not include data from unit 2."""

def test_feature_count():
    """Feature-engineered DataFrame should have expected number of columns."""

def test_no_nulls_in_features():
    """Feature DataFrame should have no nulls (min_periods=1 handles edges)."""
```

### `test_models.py`
```python
def test_regressor_mae_below_threshold():
    """Best regressor MAE should be below 25 cycles on validation set."""

def test_classifier_recall_above_threshold():
    """Best classifier recall should be above 0.80 on validation set."""

def test_model_files_exist():
    """Trained model .joblib files should exist after training."""
```

---

## Phase 9: Documentation

### README.md Structure

```markdown
# Predictive Maintenance & Anomaly Detection Dashboard

One-paragraph summary.

## Problem Statement
What business problem does this solve? (Equipment failure costs, unplanned downtime)

## Approach
Architecture diagram (ASCII or image). Brief description of each phase.

## Results
- Best regression model: {name}, MAE = {value} cycles
- Best classification model: {name}, F1 = {value}, Recall = {value}
- Clustering: {k} operating regimes identified

## Dashboard Screenshots
[Include 2-3 screenshots of the Streamlit dashboard]

## Setup
\```bash
git clone ...
cd predictive-maintenance-dashboard
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # add API key for AI reports
python -m src.data_pipeline  # download and process data
jupyter notebook  # run notebooks 01-05
streamlit run dashboard/app.py
\```

## Tech Stack
Python, pandas, scikit-learn, Streamlit, Plotly, SQLite, Anthropic API

## Project Structure
[tree output]
```

### `data/README.md`

Document every column in the processed dataset with name, type, description, and valid range. Include the data source URL and license.

### `docs/methodology.md`

- Why RUL was capped at 125
- Why the 30-cycle threshold for the binary label
- Why engine-level (not row-level) train/test split
- Why recall matters more than precision for this problem
- Feature selection rationale

---

## Dependencies

```
# requirements.txt
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
plotly>=5.15
streamlit>=1.28
joblib>=1.3
pyarrow>=12.0
anthropic>=0.40
python-dotenv>=1.0
pytest>=7.4
```

---

## .gitignore

```
data/raw/
models/*.joblib
reports/maintenance_report_*.md
.env
__pycache__/
*.pyc
.ipynb_checkpoints/
venv/
.venv/
```

---

## Environment Variables

```
# .env.example
ANTHROPIC_API_KEY=your-key-here
```

---

## Execution Order

Follow this exact sequence. Each phase depends on the output of the previous one.

```
Phase 1 → data/processed/train_processed.parquet + equipment.db
Phase 2 → EDA notebook complete with figures saved to reports/figures/
Phase 3 → data/processed/features.parquet
Phase 4 → models/*.joblib + reports/model_metrics.json
Phase 5 → Model monitoring notebook complete
Phase 6 → Dashboard functional at localhost:8501
Phase 7 → AI report generation working
Phase 8 → All tests passing
Phase 9 → README and docs complete
```

**Do not skip phases or work out of order.** Each phase produces artifacts consumed by later phases.

---

## Quality Checklist

Before considering the project complete, verify:

- [ ] `data/raw/` contains the downloaded C-MAPSS FD001 files
- [ ] `data/processed/train_processed.parquet` exists and passes validation
- [ ] `data/processed/equipment.db` has a `sensor_readings` table
- [ ] All 5 notebooks run end-to-end without errors
- [ ] EDA notebook has at least 6 visualizations with explanatory markdown
- [ ] `data/processed/features.parquet` exists with rolling + engineered features
- [ ] 3 regression models trained and evaluated
- [ ] 3 classification models trained and evaluated
- [ ] K-Means clustering complete with elbow plot and PCA visualization
- [ ] `models/` contains 4 `.joblib` files (regressor, classifier, kmeans, scaler)
- [ ] `reports/model_metrics.json` exists with all metrics populated
- [ ] Model monitoring notebook shows drift analysis
- [ ] Streamlit dashboard runs with 4 functional pages
- [ ] AI report generation works (or graceful fallback if no API key)
- [ ] `pytest` passes all tests
- [ ] README has setup instructions, results summary, and screenshots
- [ ] `docs/methodology.md` explains key design decisions
- [ ] No hardcoded file paths (use relative paths or config)
- [ ] No API keys committed to git

---

## Common Pitfalls to Avoid

1. **Row-level train/test split.** Never split randomly by row. Always split by `unit_id`. Random splitting leaks temporal information from the same engine into both sets.

2. **Not capping RUL.** Without the cap at 125, the model wastes capacity trying to distinguish RUL=200 from RUL=180, which is meaningless for maintenance decisions.

3. **Cross-engine rolling features.** When computing rolling statistics, always `groupby('unit_id')` first. Otherwise the last cycles of engine N bleed into the first cycles of engine N+1.

4. **Ignoring class imbalance.** The `failing` label is heavily imbalanced (most cycles are healthy). Use `class_weight='balanced'` or the evaluation will look artificially good.

5. **Using test set for feature selection.** All feature selection decisions must be made on training data only. Never peek at test/validation distributions.

6. **Overcomplicating the dashboard.** Keep it clean and functional. Four pages with clear purpose beats ten pages of noise. Every chart should answer a specific question.

7. **Skipping the business framing.** Every notebook section and dashboard page should connect back to a business question: "When will this engine fail?", "Which engines need attention now?", "What does the fleet look like overall?" This is what separates an analyst project from a pure ML exercise.
