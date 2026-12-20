import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

from features import add_domain_features, get_feature_columns
from preprocessing import build_model_pipeline


def benchmark_inference_ms(pipe, X_batch: pd.DataFrame, repeats: int = 50) -> float:
    """Measure average inference latency (ms) for a single 64-combination scheduling step."""
    _ = pipe.predict(X_batch)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = pipe.predict(X_batch)
    return ((time.perf_counter() - t0) / repeats) * 1000.0


def train_save_and_evaluate(
    train_path: str = "data/processed/train.csv",
    test_path: str = "data/processed/test_locked.csv",
    model_out_path: str = "models/scheduler_model.joblib",
    results_out_path: str = "results/tables/final_test_metrics.csv",
) -> None:
    # 1. Load datasets
    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    # Verify zero round overlap between train and locked test
    train_rounds = set(train_raw["round_id"])
    test_rounds = set(test_raw["round_id"])
    assert train_rounds.isdisjoint(test_rounds), "ERROR: Overlapping round_id between train and test!"

    # 2. Stateless domain feature engineering (B4)
    train_feat = add_domain_features(train_raw)
    test_feat = add_domain_features(test_raw)

    num_cols, cat_cols = get_feature_columns("B4", include_raw=True)
    expected_cols = num_cols + cat_cols

    X_train = train_feat[expected_cols]
    y_train = train_feat["response_time_sec"].to_numpy()

    X_test = test_feat[expected_cols]
    y_test = test_feat["response_time_sec"].to_numpy()

    # Explicit leakage and column-order guards
    for name, df_x in [("X_train", X_train), ("X_test", X_test)]:
        assert "round_id" not in df_x.columns and "response_time_sec" not in df_x.columns, (
            f"ERROR: Leakage column detected in {name}!"
        )
        assert list(df_x.columns) == expected_cols, (
            f"ERROR: Unexpected feature column order in {name}!"
        )

    # 3. Build winning tuned pipeline: XGBoost (log1p)
    best_xgb = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
    )

    final_pipe = build_model_pipeline(
        estimator=best_xgb,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_mode="log1p",
        scale_numeric=False,
    )

    # 4. Final fit strictly on full train.csv (96 rounds)
    t_fit = time.perf_counter()
    final_pipe.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t_fit

    # 5. Save pipeline artifact for live Kubernetes scheduler
    Path(model_out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, model_out_path)
    print(f"Saved final pipeline -> '{model_out_path}' (fit time: {fit_sec:.2f}s)")

    # 6. Single final evaluation on locked test set (24 rounds)
    preds = final_pipe.predict(X_test)
    abs_err = np.abs(y_test - preds)
    infer_64_ms = benchmark_inference_ms(final_pipe, X_test.iloc[:64])

    metrics = {
        "Model": "XGBoost (log1p)",
        "Train_Rows": len(X_train),
        "Train_Rounds": len(train_rounds),
        "Test_Rows": len(X_test),
        "Test_Rounds": len(test_rounds),
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(root_mean_squared_error(y_test, preds)),
        "R2": float(r2_score(y_test, preds)),
        "Median_AE": float(np.median(abs_err)),
        "P90_AE": float(np.percentile(abs_err, 90)),
        "P95_AE": float(np.percentile(abs_err, 95)),
        "Max_AE": float(np.max(abs_err)),
        "Fit_sec": float(fit_sec),
        "Infer_64_ms": float(infer_64_ms),
    }

    Path(results_out_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(results_out_path, index=False)

    print("\n=== FINAL LOCKED TEST EVALUATION (24 unseen rounds) ===")
    print(f"MAE        : {metrics['MAE']:.3f} s  (CV: 0.901 ± 0.062 s)")
    print(f"RMSE       : {metrics['RMSE']:.3f} s  (CV: 1.505 ± 0.311 s)")
    print(f"R²         : {metrics['R2']:.3f}    (CV: 0.489 ± 0.092)")
    print(f"Median AE  : {metrics['Median_AE']:.3f} s  (CV: 0.636 s)")
    print(f"P90 AE     : {metrics['P90_AE']:.3f} s  (CV: 1.922 s)")
    print(f"P95 AE     : {metrics['P95_AE']:.3f} s  (CV: 2.600 s)")
    print(f"Max AE     : {metrics['Max_AE']:.3f} s")
    print(f"Infer (64) : {metrics['Infer_64_ms']:.2f} ms")
    print(f"\nSaved metrics -> '{results_out_path}'")


if __name__ == "__main__":
    train_save_and_evaluate()