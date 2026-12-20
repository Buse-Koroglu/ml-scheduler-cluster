# ML-Based Kubernetes Pod Scheduler

A machine learning pipeline that predicts end-to-end HTTP response time (`response_time_sec`) for candidate pod placements (`db_node`, `backend_node`, `frontend_node`) in a heterogeneous 4-worker Kubernetes (`kind`) cluster.

## Project Structure

```text
ml-scheduler-cluster/
├── app/                                  # 3-tier microservice app (Frontend, Backend, PostgreSQL)
├── infrastructure/
│   └── kind-config.yaml                  # Heterogeneous 4-worker kind cluster configuration
├── data/
│   ├── raw/
│   │   ├── dataset_raw.csv               # Raw measurements (120 rounds × 64 combinations)
│   │   └── dataset_pilot_backup.csv      # Pilot backup (gitignored)
│   └── processed/
│       ├── dataset_clean.csv             # Cleaned dataset (7,429 valid rows)
│       ├── timeouts_and_anomalies.csv    # Separated timeouts and low outliers (< 1.0s)
│       ├── train.csv                     # Active development pool (96 rounds, 80%)
│       └── test_locked.csv               # Locked final test set (24 rounds, 20%)
├── src/
│   ├── collect_data.py                   # Automated K8s deployment, stress-ng & metric collector
│   ├── clean_data.py                     # Anomaly filtering, column pruning & sanity checks
│   ├── eda.py                            # Exploratory data analysis (ydata-profiling)
│   ├── split_data.py                     # Leakage-free StratifiedGroupKFold train/test split
│   ├── features.py                       # Row-wise domain feature engineering (H1–H4)
│   └── features_ablation.py              # 5-Fold SGKF ablation study (B0–B4 + no-raw checks)
├── results/
│   ├── tables/
│   │   ├── ablation_results.csv          # Initial B0–B4 ablation metrics
│   │   └── ablation_results_extended.csv # Extended ablation metrics (with B3/B4 no-raw)
│   ├── figures/
│   │   └── ablation_comparison.png       # 5-Fold SGKF ablation plot (MAE, RMSE, R²)
│   └── reports/
│       └── eda_report.html               # Automated profiling report (gitignored)
├── models/                               # Saved trained models (upcoming)
├── logs/
│   └── collection.log                    # Data collection logs (gitignored)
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

## Work Completed So Far

### 1. Data Collection (`src/collect_data.py`)
* Evaluated all $4^3 = 64$ possible `(DB, Backend, Frontend)` placement combinations per round across **120 rounds**.
* Injected randomized per-node background load (`0%`, `25%`, `50%`, `70%`) using `stress-ng` and recorded pre-placement ($t_0$) node CPU/RAM usage alongside resulting HTTP response times.

### 2. Data Cleaning (`src/clean_data.py`)
* Isolated timeout records (`status == 'timeout'`), non-success statuses, and low-latency outliers (`response_time_sec < 1.0s`) into `data/processed/timeouts_and_anomalies.csv`.
* Dropped non-informative/metadata/leakage columns (`timestamp`, `status`, `*_cpu_cap`, `*_mem_cap`, `*_stress`).
* Verified **7,429 clean rows**, zero missing values, balanced node placements, and full coverage of all **64/64** placement combinations.

### 3. Leakage-Free Train/Test Split (`src/split_data.py`)
* Split `dataset_clean.csv` **80% / 20%** using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`:
  * **Grouping:** `round_id` (zero round overlap between train and test).
  * **Stratification:** round-level mean `cluster_cpu_utilization` quartiles (`q=4`).
* `test_locked.csv` (24 rounds) remains strictly locked until final evaluation.

### 4. Feature Engineering (`src/features.py`)
All **26 domain features** are computed deterministically and row-wise using only pre-placement ($t_0$) telemetry, static node capacities, and the candidate placement plan (zero data leakage):

* **H1 — Direct Service-to-Node Mapping (12):** `*_cpu_util`, `*_mem_util`, `*_available_cpu_m`, `*_available_mem_mi` for `db`, `backend`, and `frontend`.
* **H2 — Bottleneck / Straggler Summaries (4):** `max_assigned_cpu_util`, `min_assigned_available_cpu_m`, `max_assigned_mem_util`, `min_assigned_available_mem_mi`.
* **H3 — Co-location & Spread Topology (4):** pairwise co-location flags (`is_db_backend_colocated`, `is_backend_frontend_colocated`, `is_db_frontend_colocated`) and `pod_spread_count`.
* **H4 — Co-location × Load Interactions (6):** zero-based co-location pressure terms for CPU and memory across all three services.

### 5. Ablation Study (`src/features_ablation.py`)
Feature groups (`H1`–`H4`) were evaluated cumulatively (`B0` → `B4`) alongside two raw-telemetry-removed controls (`B3_no_raw`, `B4_no_raw`) on `data/processed/train.csv` (96 rounds) using **5-Fold `StratifiedGroupKFold`** on identical splits for both `Ridge` (`log1p`/`expm1` target transform) and `RandomForestRegressor`.

* **Cumulative Gains (`B0` → `B4`):** Adding all 26 domain features consistently improved `Ridge`, cutting MAE by **16.3%** (`1.098s → 0.919s`), reducing RMSE (`1.723s → 1.523s`), and raising R² (`0.328 → 0.476`). **H1** (direct service-to-node mapping) and **H3** (co-location topology) accounted for the majority of the gain, while **H4** added a marginal improvement. `RandomForest` improved modestly from `B0` to `B4` (MAE: `1.019s → 1.003s`, R²: `0.445`).
* **Raw Telemetry Check (`B3_no_raw`, `B4_no_raw`):** Removing raw `w1..w4` CPU/RAM columns degraded both models (`Ridge` MAE rose to `0.976s`, R² dropped to `0.434`; `RandomForest` MAE rose to `1.027s`, R² dropped to `0.418`), confirming that cluster-wide ambient load on the shared `kind` host carries useful predictive signal.
* **Selected Feature Set:** **`B4` (37 features: 11 raw + 26 engineered)** is locked for downstream model comparison.

Full per-stage metrics (`mean ± std`) and plots are available in `results/tables/ablation_results_extended.csv` and `results/figures/ablation_comparison.png`.

## How to Run

Activate the virtual environment and run scripts from the repository root:

```bash
source .venv/bin/activate

# Data cleaning & train/test split
python3 src/clean_data.py
python3 src/split_data.py

# 5-Fold SGKF feature ablation
python3 src/features_ablation.py
```