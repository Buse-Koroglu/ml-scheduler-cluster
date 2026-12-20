import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor

from features import add_domain_features, get_feature_columns
from preprocessing import build_model_pipeline, make_cv_strata

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_base_models() -> list[tuple[str, object, bool]]:
    """Return (model_name, estimator, scale_numeric) tuples for fair comparison."""
    models = [
        ("Ridge", Ridge(alpha=1.0), True),
        (
            "ElasticNet",
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=42),
            True,
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor(
                max_iter=300,
                max_depth=8,
                learning_rate=0.05,
                min_samples_leaf=20,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42,
            ),
            False,
        ),
        (
            "MLP",
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-2,
                batch_size=64,
                learning_rate_init=1e-3,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                random_state=42,
            ),
            True,
        ),
    ]

    if HAS_XGBOOST:
        models.append((
            "XGBoost",
            XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ))
    return models


def benchmark_inference_ms(pipe, X_batch: pd.DataFrame, repeats: int = 50) -> float:
    """Measure average inference latency (ms) for a single 64-combination scheduling step."""
    _ = pipe.predict(X_batch)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = pipe.predict(X_batch)
    return ((time.perf_counter() - t0) / repeats) * 1000.0


def plot_comparison(results_df: pd.DataFrame, out_path: str) -> None:
    """Save side-by-side MAE, R², and 64-combo inference latency chart."""
    df_plot = results_df.sort_values("MAE_mean", ascending=True).reset_index(drop=True)
    labels = [f"{r.Model}\n({r.Target})" for r in df_plot.itertuples()]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    axes[0].barh(labels, df_plot["MAE_mean"], xerr=df_plot["MAE_std"], color="#2b6cb0", capsize=3)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE (s) — lower is better")
    axes[0].set_title("5-Fold SGKF MAE")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(labels, df_plot["R2_mean"], xerr=df_plot["R2_std"], color="#2f855a", capsize=3)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("R² — higher is better")
    axes[1].set_title("5-Fold SGKF R²")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    axes[2].barh(labels, df_plot["Infer_64_ms_mean"], color="#dd6b20")
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Latency for 64 placements (ms)")
    axes[2].set_title("Inference Speed (64 combos)")
    axes[2].grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Model Family Comparison on Locked B4 Feature Set (37 features)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_comparison(train_path: str = "data/processed/train.csv") -> pd.DataFrame:
    if not HAS_XGBOOST:
        print("[Info] 'xgboost' not installed; skipping XGBoost. Install with: pip install xgboost\n")

    # Strictly train.csv (test_locked.csv is NEVER touched here)
    train_raw = pd.read_csv(train_path)
    train_feat = add_domain_features(train_raw)

    num_cols, cat_cols = get_feature_columns("B4", include_raw=True)
    expected_cols = num_cols + cat_cols
    X = train_feat[expected_cols]

    # Explicit leakage and column-order guards
    assert "round_id" not in X.columns and "response_time_sec" not in X.columns, (
        "ERROR: Leakage column detected in X!"
    )
    assert list(X.columns) == expected_cols, (
        "ERROR: Unexpected feature column order!"
    )

    y = train_feat["response_time_sec"].to_numpy()
    groups = train_feat["round_id"].to_numpy()
    strata = make_cv_strata(train_raw).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(X, strata, groups=groups))

    rows = []
    print(f"=== Running 5-Fold SGKF Model Comparison on B4 ({len(expected_cols)} features) ===\n")

    for model_name, base_est, scale_num in get_base_models():
        for target_mode in ["raw", "log1p"]:
            maes, rmses, r2s, fit_times, infer_ms_list = [], [], [], [], []

            for train_idx, val_idx in folds:
                X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_va = y[train_idx], y[val_idx]

                pipe = build_model_pipeline(
                    estimator=base_est,
                    num_cols=num_cols,
                    cat_cols=cat_cols,
                    target_mode=target_mode,
                    scale_numeric=scale_num,
                )

                t_start = time.perf_counter()
                pipe.fit(X_tr, y_tr)
                fit_times.append(time.perf_counter() - t_start)

                preds = pipe.predict(X_va)
                maes.append(mean_absolute_error(y_va, preds))
                rmses.append(root_mean_squared_error(y_va, preds))
                r2s.append(r2_score(y_va, preds))

                infer_ms_list.append(benchmark_inference_ms(pipe, X_va.iloc[:64]))

            row = {
                "Model": model_name,
                "Target": target_mode,
                "Scaled": scale_num,
                "MAE_mean": float(np.mean(maes)),
                "MAE_std": float(np.std(maes)),
                "RMSE_mean": float(np.mean(rmses)),
                "RMSE_std": float(np.std(rmses)),
                "R2_mean": float(np.mean(r2s)),
                "R2_std": float(np.std(r2s)),
                "Fit_sec_mean": float(np.mean(fit_times)),
                "Infer_64_ms_mean": float(np.mean(infer_ms_list)),
            }
            rows.append(row)
            print(
                f"{model_name:20s} [{target_mode:5s}] | "
                f"MAE: {row['MAE_mean']:.3f} ± {row['MAE_std']:.3f}s | "
                f"RMSE: {row['RMSE_mean']:.3f} ± {row['RMSE_std']:.3f}s | "
                f"R2: {row['R2_mean']:.3f} ± {row['R2_std']:.3f} | "
                f"Fit: {row['Fit_sec_mean']:.2f}s | "
                f"Infer(64): {row['Infer_64_ms_mean']:.2f}ms"
            )

    results_df = pd.DataFrame(rows).sort_values("MAE_mean", ascending=True).reset_index(drop=True)

    table_path = "results/tables/model_comparison.csv"
    fig_path = "results/figures/model_comparison.png"
    Path(table_path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(table_path, index=False)
    plot_comparison(results_df, fig_path)

    print(f"\nSaved table  -> '{table_path}'")
    print(f"Saved figure -> '{fig_path}'")
    return results_df


if __name__ == "__main__":
    run_comparison()