import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def build_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer with stateful preprocessing steps.
    Must always be fit strictly inside each CV training fold.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline(cat_steps), cat_cols),
    ])


def build_model_pipeline(
    estimator,
    num_cols: list[str],
    cat_cols: list[str],
    target_mode: str = "raw",
    scale_numeric: bool = True,
) -> Pipeline:
    """
    Wrap preprocessing + optional log1p target transform + estimator
    into a single reproducible scikit-learn Pipeline.
    """
    if target_mode not in {"raw", "log1p"}:
        raise ValueError(f"Unsupported target_mode '{target_mode}'. Use 'raw' or 'log1p'.")

    preprocessor = build_preprocessor(
        num_cols=num_cols,
        cat_cols=cat_cols,
        scale_numeric=scale_numeric,
    )

    model = (
        TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        if target_mode == "log1p"
        else estimator
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])