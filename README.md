# ML-Based Kubernetes Pod Scheduler

A machine learning pipeline that predicts end-to-end HTTP response time (`response_time_sec`) for candidate pod placements (`db_node`, `backend_node`, `frontend_node`) in a heterogeneous 4-worker Kubernetes (`kind`) cluster.

## Project Structure

```text
ml-scheduler-cluster/
├── app/                                   # 3-tier microservice app (Frontend, Backend, PostgreSQL)
├── infrastructure/
│   └── kind-config.yaml                   # Heterogeneous 4-worker kind cluster configuration
├── data/
│   ├── raw/
│   │   ├── dataset_raw.csv                # Raw measurements (120 rounds × 64 combinations)
│   │   └── dataset_pilot_backup.csv       # Pilot backup (gitignored)
│   └── processed/
│       ├── dataset_clean.csv              # Cleaned dataset (7,429 valid rows)
│       ├── timeouts_and_anomalies.csv     # Separated timeouts and low outliers (< 1.0s)
│       ├── train.csv                      # Active development pool (96 rounds, 5,967 rows)
│       └── test_locked.csv                # Locked final test set (24 rounds, 1,462 rows)
├── src/
│   ├── collect_data.py                    # Automated K8s deployment, stress-ng & metric collector
│   ├── clean_data.py                      # Anomaly filtering, column pruning & sanity checks
│   ├── eda.py                             # Exploratory data analysis (ydata-profiling)
│   ├── split_data.py                      # Leakage-free StratifiedGroupKFold train/test split
│   ├── features.py                        # Row-wise domain feature engineering (H1–H4)
│   ├── features_ablation.py               # 5-Fold SGKF ablation study (B0–B4 + no-raw checks)
│   ├── preprocessing.py                   # Reusable leak-free ColumnTransformer & Pipeline builders
│   ├── train_model_compare.py             # 5-Fold SGKF benchmark across 6 model families (raw vs log1p)
│   ├── tune_and_analyze.py                # GridSearchCV tuning & OOF residual diagnostics
│   └── evaluate_final_model.py            # Final fit, artifact saving & locked test evaluation
├── models/
│   └── scheduler_model.joblib             # Final saved XGBoost (log1p) pipeline
├── results/
│   ├── tables/
│   │   ├── ablation_results.csv           # Initial B0–B4 ablation metrics
│   │   ├── ablation_results_extended.csv  # Extended ablation metrics (with B3/B4 no-raw)
│   │   ├── model_comparison.csv           # 6-model × (raw, log1p) CV benchmark
│   │   ├── tuning_summary.csv             # Tuned top-4 candidate summary & best hyperparameters
│   │   ├── residual_error_by_load.csv     # OOF error breakdown across CPU load quartiles
│   │   └── final_test_metrics.csv         # Final unseen test evaluation metrics
│   ├── figures/
│   │   ├── ablation_comparison.png        # 5-Fold SGKF ablation plot (MAE, RMSE, R²)
│   │   ├── model_comparison.png           # Model comparison (MAE, R², 64-combo latency)
│   │   └── residual_analysis.png          # OOF Actual vs Predicted & Residuals vs Predicted
│   └── reports/
│       └── eda_report.html                # Automated profiling report (gitignored)
├── logs/
│   └── collection.log                     # Data collection logs (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Cluster & Data Specifications

Experiments run on a heterogeneous 4-worker `kind` cluster with fixed cgroup resource limits:

| Worker Node | Prefix | CPU Capacity | Memory Capacity |
| :--- | :---: | :---: | :---: |
| `ml-scheduler-cluster-worker` | `w1` | 1000m (1.0 core) | 1280 MiB |
| `ml-scheduler-cluster-worker2` | `w2` | 1500m (1.5 core) | 1792 MiB |
| `ml-scheduler-cluster-worker3` | `w3` | 2000m (2.0 core) | 2048 MiB |
| `ml-scheduler-cluster-worker4` | `w4` | 3000m (3.0 core) | 2048 MiB |

## Pipeline & Results

### 1. Data Collection & Cleaning (`src/collect_data.py`, `src/clean_data.py`)
* Evaluated all $4^3 = 64$ `(DB, Backend, Frontend)` placement combinations per round across **120 rounds** under randomized per-node `stress-ng` background loads (`0%`, `25%`, `50%`, `70%`).
* Isolated timeouts, non-success statuses, and low-latency outliers (`response_time_sec < 1.0s`), and removed metadata/leakage columns (`timestamp`, `status`, `*_cpu_cap`, `*_mem_cap`, `*_stress`).
* Produced **7,429 clean rows** with zero missing values and full coverage of all **64/64** placement combinations.

### 2. Leakage-Free Train/Test Split (`src/split_data.py`)
* Split `dataset_clean.csv` **80% / 20%** via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `round_id` (zero overlap) and stratified by round-level mean `cluster_cpu_utilization` quartiles (`q=4`).
* `train.csv` (96 rounds, 5,967 rows) is used for all development, ablation, model selection, and tuning; `test_locked.csv` (24 rounds, 1,462 rows) is held out for the single final evaluation.

### 3. Feature Engineering & Ablation (`src/features.py`, `src/features_ablation.py`)
* Engineered **26 stateless, row-wise domain features** from pre-placement ($t_0$) telemetry and static node capacities: **H1** service-to-node metrics (12), **H2** bottleneck summaries (4), **H3** co-location & spread topology (4), and **H4** co-location × load pressure interactions (6).
* Feature groups were evaluated cumulatively (`B0` → `B4`) alongside raw-telemetry-removed controls (`B3_no_raw`, `B4_no_raw`) on `train.csv` using 5-Fold `StratifiedGroupKFold`. Adding `H1`–`H4` reduced `Ridge (log1p)` MAE by **16.3%** (`1.098s → 0.919s`, R² `0.328 → 0.476`), while removing raw `w1..w4` telemetry degraded both models.
* **`B4` (37 features: 11 raw + 26 engineered)** is locked for modeling. Full metrics and plots are in `results/tables/ablation_results_extended.csv` and `results/figures/ablation_comparison.png`.

### 4. Preprocessing & Model Comparison (`src/preprocessing.py`, `src/train_model_compare.py`)
* All stateful steps (`SimpleImputer(median)` / `StandardScaler` for numeric features; `SimpleImputer(most_frequent)` / `OneHotEncoder(handle_unknown="ignore")` for categorical node features) are wrapped inside a reusable `ColumnTransformer` + `Pipeline` fit strictly on each training fold. Numeric scaling is applied only to scale-sensitive models (`Ridge`, `ElasticNet`, `MLP`).
* Benchmarked 6 model families (`Ridge`, `ElasticNet`, `RandomForest`, `HistGradientBoosting`, `XGBoost`, `MLP`) on both `raw` and `log1p` targets under identical 5-Fold `StratifiedGroupKFold` splits.
* Target `log1p` transformation yielded the largest accuracy gain across tree-based and linear models (e.g., `XGBoost` MAE: `1.030s → 0.934s`, `Ridge`: `0.981s → 0.919s`). `RandomForest` was eliminated due to inference latency (~68.7 ms per 64 combos) and `ElasticNet` due to lower accuracy.

### 5. Hyperparameter Tuning & Residual Analysis (`src/tune_and_analyze.py`)
Tuned the top 4 candidates via `GridSearchCV` on the same 5-Fold `StratifiedGroupKFold` splits and generated out-of-fold (OOF) residual diagnostics:

| Model (Target) | MAE (s) | RMSE (s) | R² | Median AE (s) | P90 AE (s) | Infer 64 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (`log1p`)** | **0.901 ± 0.062** | **1.505 ± 0.311** | **0.489 ± 0.092** | **0.636** | **1.922** | 4.13 |
| HistGradientBoosting (`log1p`) | 0.913 ± 0.063 | 1.512 ± 0.313 | 0.484 ± 0.093 | 0.641 | 1.939 | 6.93 |
| Ridge (`log1p`) | 0.919 ± 0.070 | 1.522 ± 0.301 | 0.477 ± 0.087 | 0.644 | 1.978 | **2.62** |
| MLP (`raw`) | 0.928 ± 0.064 | 1.505 ± 0.283 | 0.488 ± 0.077 | 0.664 | 1.957 | 3.81 |

* **Winning Configuration:** `XGBoost (log1p)` with `learning_rate=0.03`, `max_depth=4`, `n_estimators=200`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.0`, `reg_lambda=5.0`.
* **Load-Level Error:** `XGBoost (log1p)` achieved the lowest MAE in all four CPU load quartiles (best in Q1: `0.791s`, R² `0.549`).
* **Residual Ceiling:** All four models under-predicted rare `15s–40s` tail spikes (`OOF_Max_AE ≈ 32.6s–33.4s`), reflecting unobservable container startup/network jitter in the shared `kind` host.

### 6. Final Evaluation & Model Artifact (`src/evaluate_final_model.py`)
The winning `XGBoost (log1p)` pipeline was refit once on the full `train.csv` (96 rounds, 5,967 rows; fit time `0.39s`), saved to `models/scheduler_model.joblib`, and evaluated once on `test_locked.csv` (24 unseen rounds, 1,462 rows):

| Metric | 5-Fold SGKF CV (`96 rounds`) | Final Locked Test (`24 rounds`) |
| :--- | :---: | :---: |
| **MAE (s)** | 0.901 ± 0.062 | **0.885** |
| **RMSE (s)** | 1.505 ± 0.311 | **1.534** |
| **R²** | 0.489 ± 0.092 | **0.472** |
| **Median AE (s)** | 0.636 | **0.621** |
| **P90 AE (s)** | 1.922 | **1.886** |
| **P95 AE (s)** | 2.600 | **2.613** |
| **Max AE (s)** | 32.645 | **31.757** |
| **Infer 64 (ms)** | 4.13 | **16.56** |

## How to Run

```bash
source .venv/bin/activate
pip install -r requirements.txt

# Data cleaning & leakage-free split
python3 src/clean_data.py
python3 src/split_data.py

# Feature ablation, model comparison & tuning
python3 src/features_ablation.py
python3 src/train_model_compare.py
python3 src/tune_and_analyze.py

# Final model fit, artifact export & locked test evaluation
python3 src/evaluate_final_model.py
```