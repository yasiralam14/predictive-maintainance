# Methodology

This document describes the analytical decisions behind the predictive maintenance pipeline built on the NASA C-MAPSS FD001 turbofan engine degradation dataset.

---

## 1. Data Source

The project uses the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) FD001** dataset, a widely-used benchmark in the prognostics and health management community.

| Property | Value |
|---|---|
| Total rows | ~20,631 (training) |
| Engine units | 100 (training), 100 (test) |
| Sensors | 21 measurements per cycle |
| Operational settings | 3 per cycle |
| Operating conditions | 1 (sea level) |
| Fault modes | 1 (HPC degradation) |

Each time series represents a single engine running from a healthy state through progressive degradation until failure. Engines start with different (unknown) levels of initial wear, and sensor readings are contaminated with realistic noise.

The FD001 subset was chosen because its single operating condition and single fault mode isolate the modeling challenge to degradation detection without the confounding effects of regime changes or multiple failure mechanisms.

---

## 2. RUL Capping at 125 Cycles

Raw Remaining Useful Life (RUL) values are computed as `max_cycle - current_cycle` for each engine. This produces large values early in each engine's life (e.g., RUL = 250 at cycle 1 of an engine that runs for 250 cycles). We clip all RUL values to a maximum of **125 cycles**.

**Why cap?** Early in an engine's life, the difference between RUL = 200 and RUL = 180 is operationally meaningless -- no maintenance decision changes based on that distinction. The engine is healthy, and predicting an exact large number adds noise to the regression target without adding value. Capping at 125 creates a piecewise target: a flat region where the engine is "healthy" and a linearly decreasing region where degradation is actively progressing. This focuses model capacity on the actionable range where maintenance planning actually begins.

This is standard practice in the prognostics community. The value of 125 follows conventions established in prior C-MAPSS benchmarking literature (Heimes 2008, Sateesh Babu et al. 2016).

---

## 3. Binary Classification Threshold (30 Cycles)

In addition to the continuous RUL regression target, we derive a binary label:

- **`failing = 1`** when `RUL <= 30`
- **`failing = 0`** when `RUL > 30`

The 30-cycle threshold represents **"needs maintenance soon"** -- a window large enough to allow parts ordering, crew scheduling, and maintenance planning, but specific enough that the alert is actionable rather than premature.

This threshold creates a natural class imbalance (roughly 15-20% of rows are labeled `failing`), which reflects real-world conditions where most observations come from healthy operating periods. The imbalance is handled through `class_weight='balanced'` in classifiers and by prioritizing recall over precision (see Section 5).

---

## 4. Engine-Level Train/Test Split

We split data **by engine unit**, not by random row sampling:

- **Training set:** Units 1-80 (80 engines)
- **Validation set:** Units 81-100 (20 engines)

**Why not random row-level splitting?** Each engine's sensor readings form a time series. Random row-level splitting would place some cycles from an engine in the training set and other cycles from the same engine in the validation set. The model would then "see the future" -- it would learn from cycle 150 of engine X during training while being asked to predict cycle 100 of engine X during validation. This temporal information leakage produces artificially inflated metrics that do not reflect real deployment performance.

Engine-level splitting ensures the model has never observed any data from the validation engines. This mirrors the real use case: a trained model must generalize to engines it has never seen before.

---

## 5. Why Recall > Precision

In predictive maintenance, the cost matrix is asymmetric:

| Outcome | Meaning | Cost |
|---|---|---|
| **False Negative** (missed failure) | Model says "healthy," engine fails | Unplanned downtime, safety risk, cascading damage, potentially catastrophic |
| **False Positive** (false alarm) | Model says "failing," engine is healthy | An unnecessary inspection -- hours of labor and minor scheduling disruption |

Missing a real failure is orders of magnitude more costly than triggering an unnecessary inspection. Therefore:

1. **We optimize for recall** (sensitivity) -- the proportion of actual failures the model correctly identifies.
2. **We use `class_weight='balanced'`** in classifiers to up-weight the minority `failing` class during training, counteracting the natural class imbalance.
3. **We evaluate with the F1 score** as the primary selection metric, which balances precision and recall but responds to improvements in both.

A model with 95% recall and 75% precision is preferable to one with 85% recall and 90% precision in this domain.

---

## 6. Feature Engineering Rationale

Raw sensor readings alone do not capture degradation dynamics. We engineer features in four categories:

### Rolling Window Statistics (window = 5 cycles)

For each sensor, we compute rolling mean, standard deviation, maximum, and minimum over a 5-cycle window (grouped by engine unit):

- **Rolling mean** smooths noise and reveals underlying trends.
- **Rolling std** captures volatility -- increasing sensor variance often precedes failure.
- **Rolling max/min** captures extreme excursions that may indicate intermittent faults.

The 5-cycle window balances responsiveness (short enough to detect rapid degradation) with stability (long enough to smooth out sensor noise). `min_periods=1` ensures early cycles still produce valid features.

### Rate of Change (First-Order Difference)

For each sensor, the cycle-over-cycle difference captures degradation speed. A sensor that is declining slowly is less urgent than one declining rapidly, even if both are at the same absolute level. Rate-of-change features let the model distinguish between stable operation and active degradation.

### Cross-Sensor Aggregates

Row-level statistics across all sensors (mean, standard deviation) capture overall engine health in a single feature. An engine where multiple sensors are simultaneously trending abnormally is in worse shape than one where a single sensor is slightly off. A normalized cycle counter (`cycle / max_cycle`) gives the model a sense of engine age.

### Correlation-Based Feature Selection (threshold = 0.05)

After feature generation, we drop any numeric feature whose absolute Pearson correlation with the RUL target is below 0.05. This removes noise features (e.g., constant sensors, uninformative rolling stats) without aggressive feature selection that risks overfitting to the training set's idiosyncrasies. The threshold is deliberately low -- we let the tree-based models handle further implicit feature selection through their splitting criteria.

Columns `unit_id`, `cycle`, `rul`, and `failing` are always retained regardless of correlation.

---

## 7. Clustering Approach

Unsupervised clustering discovers natural groupings among engines that may correspond to different manufacturing batches, operating environments, or degradation patterns.

### Methodology

1. **Aggregate to engine level:** Compute the mean of each sensor feature across all cycles for each engine unit. This produces one row per engine summarizing its typical sensor profile.
2. **Standardize with StandardScaler:** Sensor readings span very different magnitudes (e.g., temperature in hundreds of degrees vs. pressure ratios near 1.0). Without normalization, high-magnitude sensors dominate Euclidean distance calculations and effectively nullify the contribution of lower-magnitude sensors.
3. **K-Means clustering:** Sweep k = {2, 3, 4, 5} and evaluate each with the silhouette score.
4. **Select optimal k:** The k with the highest silhouette score is chosen as the best clustering. Inertia (within-cluster sum of squares) is tracked as a secondary elbow-method diagnostic.
5. **PCA projection:** The standardized feature space is projected to 2 dimensions via PCA for visualization purposes only -- clustering is performed in the full feature space.

### Interpretation

The resulting clusters can be used to:

- Identify subpopulations of engines with distinct degradation profiles.
- Tailor maintenance schedules per cluster rather than applying fleet-wide thresholds.
- Detect outlier engines that do not fit any cluster well.

---

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation. *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*.
- Heimes, F. O. (2008). Recurrent Neural Networks for Remaining Useful Life Estimation. *IEEE International Conference on Prognostics and Health Management*.
- Sateesh Babu, G., Zhao, P., & Li, X. (2016). Deep Convolutional Neural Network Based Regression Approach for Estimation of Remaining Useful Life. *Database Systems for Advanced Applications (DASFAA)*.
