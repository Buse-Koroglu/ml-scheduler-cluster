import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from features import add_domain_features, get_feature_columns
from preprocessing import build_model_pipeline, make_cv_strata


def get_candidates() -> list[dict]:
    """Return the 4 selected candidates with focused, fast hyperparameter grids."""
    return [
        {
            "name": "Ridge",
            "target_mode": "log1p",
            "scale_numeric": True,
            "estimator": Ridge(),
            "param_grid": {
                "model__regressor__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
            },
        },
        {
            "name": "XGBoost",
            "target_mode": "log1p",
            "scale_numeric": False,
            "estimator": XGBRegressor(
                objective="reg:squarederror",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            ),
            "param_grid": {
                "model__regressor__n_estimators": [200, 400],
                "model__regressor__max_depth": [4, 6, 8],
                "model__regressor__learning_rate": [0.03, 0.05],
                "model__regressor__reg_alpha": [0.0, 0.1],
                "model__regressor__reg_lambda": [1.0, 5.0],
            },
        },
        {
            "name": "HistGradientBoosting",
            "target_mode": "log1p",
            "scale_numeric": False,
            "estimator": HistGradientBoostingRegressor(
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42,
            ),
            "param_grid": {
                "model__regressor__max_iter": [200, 400],
                "model__regressor__max_depth": [6, 8, 12],
                "model__regressor__learning_rate": [0.03, 0.05],
                "model__regressor__min_samples_leaf": [15, 25, 40],
                "model__regressor__l2_regularization": [0.0, 1.0],
            },
        },
        {
            "name": "MLP",
            "target_mode": "raw",
            "scale_numeric": True,
            "estimator": MLPRegressor(
                batch_size=64,
                max_iter=400,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                random_state=42,
            ),
            "param_grid": {
                "model__hidden_layer_sizes": [(64, 32), (128, 64), (64, 64)],
                "model__alpha": [1e-3, 1e-2, 5e-2],
                "model__learning_rate_init": [1e-3, 5e-4],
            },
        },
    ]


def benchmark_inference_ms(pipe, X_batch: pd.DataFrame, repeats: int = 50) -> float:
    """Measure average inference latency (ms) for a single 64-combination scheduling step."""
    _ = pipe.predict(X_batch)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = pipe.predict(X_batch)
    return ((time.perf_counter() - t0) / repeats) * 1000.0


def compute_oof_predictions(best_pipe, X: pd.DataFrame, y: np.ndarray, folds: list) -> np.ndarray:
    """Compute leak-free out-of-fold predictions using the tuned pipeline on identical splits."""
    oof_preds = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in folds:
        fold_pipe = clone(best_pipe)
        fold_pipe.fit(X.iloc[train_idx], y[train_idx])
        oof_preds[val_idx] = fold_pipe.predict(X.iloc[val_idx])
    return oof_preds


def plot_residuals(
    y_true: np.ndarray,
    oof_dict: dict[str, np.ndarray],
    strata: np.ndarray,
    out_path: str,
) -> None:
    """Save 2x4 residual diagnostics figure: Actual vs Predicted & Residuals vs Predicted."""
    names = list(oof_dict.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 8.2))

    min_v = float(np.min(y_true))
    max_v = float(np.max(y_true))

    for col_idx, name in enumerate(names):
        preds = oof_dict[name]
        residuals = y_true - preds

        # Row 1: Actual vs Predicted
        ax_top = axes[0, col_idx]
        sc = ax_top.scatter(preds, y_true, c=strata, cmap="viridis", alpha=0.28, s=10)
        ax_top.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.2)
        ax_top.set_title(name, fontsize=11, fontweight="bold")
        ax_top.set_xlabel("Predicted RT (s)")
        if col_idx == 0:
            ax_top.set_ylabel("Actual RT (s)")
        ax_top.grid(alpha=0.3)

        # Row 2: Residuals vs Predicted
        ax_bot = axes[1, col_idx]
        ax_bot.scatter(preds, residuals, c=strata, cmap="viridis", alpha=0.28, s=10)
        ax_bot.axhline(0.0, color="red", linestyle="--", linewidth=1.2)
        ax_bot.set_xlabel("Predicted RT (s)")
        if col_idx == 0:
            ax_bot.set_ylabel("Residual (Actual − Pred) (s)")
        ax_bot.grid(alpha=0.3)

    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.65, pad=0.02)
    cbar.set_label("Cluster CPU Load Quartile (0=Low, 3=High)")

    fig.suptitle(
        "Out-of-Fold Residual Diagnostics (Tuned Candidates on B4, 5-Fold SGKF)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_tuning_and_analysis(train_path: str = "data/processed/train.csv") -> None:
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

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    summary_rows = []
    load_rows = []
    oof_dict = {}

    print(f"=== Tuning & OOF Residual Analysis on B4 ({len(expected_cols)} features) ===\n")

    for cfg in get_candidates():
        name = cfg["name"]
        target_mode = cfg["target_mode"]
        label = f"{name} ({target_mode})"

        pipe = build_model_pipeline(
            estimator=cfg["estimator"],
            num_cols=num_cols,
            cat_cols=cat_cols,
            target_mode=target_mode,
            scale_numeric=cfg["scale_numeric"],
        )

        search = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            cv=folds,
            scoring=scoring,
            refit="mae",
            n_jobs=-1,
            verbose=0,
        )

        t0 = time.perf_counter()
        search.fit(X, y)
        search_sec = time.perf_counter() - t0

        best_idx = search.best_index_
        best_pipe = search.best_estimator_

        # OOF residual diagnostics
        oof_preds = compute_oof_predictions(best_pipe, X, y, folds)
        oof_dict[label] = oof_preds
        abs_err = np.abs(y - oof_preds)

        # Inference benchmark (64 combos)
        infer_ms = benchmark_inference_ms(best_pipe, X.iloc[:64])

        # Clean best param names for readable output
        clean_params = {
            k.replace("model__regressor__", "").replace("model__", ""): v
            for k, v in search.best_params_.items()
        }

        summary_row = {
            "Model": name,
            "Target": target_mode,
            "MAE_mean": float(-search.cv_results_["mean_test_mae"][best_idx]),
            "MAE_std": float(search.cv_results_["std_test_mae"][best_idx]),
            "RMSE_mean": float(-search.cv_results_["mean_test_rmse"][best_idx]),
            "RMSE_std": float(search.cv_results_["std_test_rmse"][best_idx]),
            "R2_mean": float(search.cv_results_["mean_test_r2"][best_idx]),
            "R2_std": float(search.cv_results_["std_test_r2"][best_idx]),
            "OOF_Median_AE": float(np.median(abs_err)),
            "OOF_P90_AE": float(np.percentile(abs_err, 90)),
            "OOF_P95_AE": float(np.percentile(abs_err, 95)),
            "OOF_Max_AE": float(np.max(abs_err)),
            "Infer_64_ms": float(infer_ms),
            "Search_sec": float(search_sec),
            "Best_Params": str(clean_params),
        }
        summary_rows.append(summary_row)

        print(
            f"{label:30s} | "
            f"MAE: {summary_row['MAE_mean']:.3f} ± {summary_row['MAE_std']:.3f}s | "
            f"RMSE: {summary_row['RMSE_mean']:.3f} ± {summary_row['RMSE_std']:.3f}s | "
            f"R2: {summary_row['R2_mean']:.3f} ± {summary_row['R2_std']:.3f} | "
            f"P90 AE: {summary_row['OOF_P90_AE']:.3f}s | "
            f"Infer(64): {infer_ms:.2f}ms"
        )
        print(f"   Best params: {clean_params}")

        # Error breakdown across CPU load quartiles (0=Low .. 3=High)
        for q in [0, 1, 2, 3]:
            mask = strata == q
            load_rows.append({
                "Model": label,
                "CPU_Quartile": q,
                "Count": int(mask.sum()),
                "Mean_Actual_RT": float(np.mean(y[mask])),
                "MAE": float(mean_absolute_error(y[mask], oof_preds[mask])),
                "RMSE": float(root_mean_squared_error(y[mask], oof_preds[mask])),
                "R2": float(r2_score(y[mask], oof_preds[mask])),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values("MAE_mean", ascending=True).reset_index(drop=True)
    load_df = pd.DataFrame(load_rows)

    summary_path = "results/tables/tuning_summary.csv"
    load_path = "results/tables/residual_error_by_load.csv"
    fig_path = "results/figures/residual_analysis.png"

    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    load_df.to_csv(load_path, index=False)
    plot_residuals(y, oof_dict, strata, fig_path)

    print(f"\nSaved tuning summary       -> '{summary_path}'")
    print(f"Saved load-quartile errors -> '{load_path}'")
    print(f"Saved residual plots       -> '{fig_path}'")


if __name__ == "__main__":
    run_tuning_and_analysis()