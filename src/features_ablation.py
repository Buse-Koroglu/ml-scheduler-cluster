import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (
    H1_FEATURES,
    H2_FEATURES,
    H3_FEATURES,
    H4_FEATURES,
    add_domain_features,
    get_feature_columns,
)


def make_cv_strata(df: pd.DataFrame) -> pd.Series:
    """Create round-level cluster_cpu_utilization quartile strata for 5-Fold SGKF."""
    cluster_cpu_util = (
        df["w1_cpu_used_m"]
        + df["w2_cpu_used_m"]
        + df["w3_cpu_used_m"]
        + df["w4_cpu_used_m"]
    ) / 7500.0
    round_means = cluster_cpu_util.groupby(df["round_id"]).mean()
    round_bins = pd.qcut(round_means, q=4, labels=[0, 1, 2, 3])
    return df["round_id"].map(round_bins).astype(int)


def validate_engineered_features(df_feat: pd.DataFrame) -> None:
    """Sanity checks on the 26 engineered features strictly within train.csv."""
    eng_cols = H1_FEATURES + H2_FEATURES + H3_FEATURES + H4_FEATURES
    n_missing = int(df_feat[eng_cols].isna().sum().sum())
    constant_cols = [c for c in eng_cols if df_feat[c].nunique(dropna=False) <= 1]

    print("=== ENGINEERED FEATURE SANITY CHECK (train.csv only) ===")
    print(f"Engineered columns : {len(eng_cols)}")
    print(f"Total missing vals : {n_missing}")
    print(f"Constant columns   : {len(constant_cols)} ({constant_cols})")

    # Quick correlation snapshot with target inside train.csv
    corrs = (
        df_feat[eng_cols + ["response_time_sec"]]
        .corr(numeric_only=True)["response_time_sec"]
        .drop("response_time_sec")
        .reindex(eng_cols)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    print("\nTop 8 correlations with response_time_sec (train.csv):")
    print(corrs.head(8).round(3).to_string())
    print("-" * 60 + "\n")


def build_pipeline(num_cols: list[str], cat_cols: list[str], model_name: str) -> Pipeline:
    """Build a leak-free preprocessing + estimator pipeline."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    if model_name == "Ridge":
        estimator = TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0),
            func=np.log1p,
            inverse_func=np.expm1,
        )
    elif model_name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def run_ablation(train_path: str = "data/processed/train.csv") -> pd.DataFrame:
    # Load strictly train.csv (test_locked.csv is NEVER touched here)
    train_raw = pd.read_csv(train_path)
    train_feat = add_domain_features(train_raw)

    validate_engineered_features(train_feat)

    y = train_feat["response_time_sec"].to_numpy()
    groups = train_feat["round_id"].to_numpy()
    strata = make_cv_strata(train_raw).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    # Materialize folds once so every level & model runs on identical splits
    folds = list(sgkf.split(train_feat, strata, groups=groups))

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    experiments = [
        ("B0", "B0", True),
        ("B1", "B1", True),
        ("B2", "B2", True),
        ("B3", "B3", True),
        ("B4", "B4", True),
        ("B3_no_raw", "B3", False),
        ("B4_no_raw", "B4", False),
    ]

    rows = []
    for model_name in ["Ridge", "RandomForest"]:
        print(f"=== Running 5-Fold SGKF Ablation: {model_name} ===")
        for label, level, include_raw in experiments:
            num_cols, cat_cols = get_feature_columns(level, include_raw=include_raw)
            X = train_feat[num_cols + cat_cols]
            pipe = build_pipeline(num_cols, cat_cols, model_name)

            cv_res = cross_validate(
                pipe,
                X,
                y,
                cv=folds,
                scoring=scoring,
                n_jobs=-1,
            )

            mae_scores = -cv_res["test_mae"]
            rmse_scores = -cv_res["test_rmse"]
            r2_scores = cv_res["test_r2"]

            row = {
                "Model": model_name,
                "Level": label,
                "Include_Raw": include_raw,
                "N_Features": len(num_cols) + len(cat_cols),
                "MAE_mean": mae_scores.mean(),
                "MAE_std": mae_scores.std(),
                "RMSE_mean": rmse_scores.mean(),
                "RMSE_std": rmse_scores.std(),
                "R2_mean": r2_scores.mean(),
                "R2_std": r2_scores.std(),
            }
            rows.append(row)
            print(
                f"  {label:10s} ({row['N_Features']:2d} cols) | "
                f"MAE: {row['MAE_mean']:.3f} ± {row['MAE_std']:.3f}s | "
                f"RMSE: {row['RMSE_mean']:.3f} ± {row['RMSE_std']:.3f}s | "
                f"R2: {row['R2_mean']:.3f} ± {row['R2_std']:.3f}"
            )
        print()

    results_df = pd.DataFrame(rows)
    results_df.to_csv("results/tables/ablation_results_extended.csv", index=False)
    print("Saved detailed results to 'results/tables/ablation_results_extended.csv'.")
    return results_df


if __name__ == "__main__":
    run_ablation()
