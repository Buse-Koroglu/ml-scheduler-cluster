import numpy as np
import pandas as pd

# Worker node mapping and fixed physical capacities (Kubernetes cgroup limits)
NODE_SPEC = {
    "ml-scheduler-cluster-worker":  {"prefix": "w1", "cpu_cap_m": 1000.0, "mem_cap_mi": 1280.0},
    "ml-scheduler-cluster-worker2": {"prefix": "w2", "cpu_cap_m": 1500.0, "mem_cap_mi": 1792.0},
    "ml-scheduler-cluster-worker3": {"prefix": "w3", "cpu_cap_m": 2000.0, "mem_cap_mi": 2048.0},
    "ml-scheduler-cluster-worker4": {"prefix": "w4", "cpu_cap_m": 3000.0, "mem_cap_mi": 2048.0},
}

RAW_CAT_COLS = ["db_node", "backend_node", "frontend_node"]
RAW_NUM_COLS = [
    "w1_cpu_used_m", "w1_mem_used_mi",
    "w2_cpu_used_m", "w2_mem_used_mi",
    "w3_cpu_used_m", "w3_mem_used_mi",
    "w4_cpu_used_m", "w4_mem_used_mi",
]

# Hypothesis feature groups (total: 12 + 4 + 4 + 6 = 26 engineered features)
H1_FEATURES = [
    "db_cpu_util", "backend_cpu_util", "frontend_cpu_util",
    "db_mem_util", "backend_mem_util", "frontend_mem_util",
    "db_available_cpu_m", "backend_available_cpu_m", "frontend_available_cpu_m",
    "db_available_mem_mi", "backend_available_mem_mi", "frontend_available_mem_mi",
]

H2_FEATURES = [
    "max_assigned_cpu_util",
    "min_assigned_available_cpu_m",
    "max_assigned_mem_util",
    "min_assigned_available_mem_mi",
]

H3_FEATURES = [
    "is_db_backend_colocated",
    "is_backend_frontend_colocated",
    "is_db_frontend_colocated",
    "pod_spread_count",
]

H4_FEATURES = [
    "db_colocation_cpu_pressure",
    "backend_colocation_cpu_pressure",
    "frontend_colocation_cpu_pressure",
    "db_colocation_mem_pressure",
    "backend_colocation_mem_pressure",
    "frontend_colocation_mem_pressure",
]

# Cumulative ablation stages
ABLATION_LEVELS = {
    "B0": [],
    "B1": H1_FEATURES,
    "B2": H1_FEATURES + H2_FEATURES,
    "B3": H1_FEATURES + H2_FEATURES + H3_FEATURES,
    "B4": H1_FEATURES + H2_FEATURES + H3_FEATURES + H4_FEATURES,
}


def _map_service_metrics(df: pd.DataFrame, node_col: str, svc_prefix: str) -> pd.DataFrame:
    """Map node-level CPU/RAM utilization and available capacity directly to a service."""
    out = pd.DataFrame(index=df.index)
    cpu_util = np.zeros(len(df), dtype=float)
    mem_util = np.zeros(len(df), dtype=float)
    avail_cpu = np.zeros(len(df), dtype=float)
    avail_mem = np.zeros(len(df), dtype=float)

    for node_name, spec in NODE_SPEC.items():
        mask = (df[node_col] == node_name).to_numpy()
        if not mask.any():
            continue
        p = spec["prefix"]
        cpu_used = df.loc[mask, f"{p}_cpu_used_m"].to_numpy(dtype=float)
        mem_used = df.loc[mask, f"{p}_mem_used_mi"].to_numpy(dtype=float)

        cpu_cap = spec["cpu_cap_m"]
        mem_cap = spec["mem_cap_mi"]

        cpu_util[mask] = cpu_used / cpu_cap
        mem_util[mask] = mem_used / mem_cap
        avail_cpu[mask] = np.maximum(0.0, cpu_cap - cpu_used)
        avail_mem[mask] = np.maximum(0.0, mem_cap - mem_used)

    out[f"{svc_prefix}_cpu_util"] = cpu_util
    out[f"{svc_prefix}_mem_util"] = mem_util
    out[f"{svc_prefix}_available_cpu_m"] = avail_cpu
    out[f"{svc_prefix}_available_mem_mi"] = avail_mem
    return out


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all 26 domain-specific features (Hypotheses 1-4) strictly row-wise
    using t0 telemetry and known static node capacities (zero data leakage).
    """
    out = df.copy()

    # Hypothesis 1: Direct service-to-node matching (12 features)
    for node_col, svc in [
        ("db_node", "db"),
        ("backend_node", "backend"),
        ("frontend_node", "frontend"),
    ]:
        svc_df = _map_service_metrics(out, node_col, svc)
        for col in svc_df.columns:
            out[col] = svc_df[col]

    # Hypothesis 2: Bottleneck / straggler summaries across assigned nodes (4 features)
    out["max_assigned_cpu_util"] = out[
        ["db_cpu_util", "backend_cpu_util", "frontend_cpu_util"]
    ].max(axis=1)
    out["min_assigned_available_cpu_m"] = out[
        ["db_available_cpu_m", "backend_available_cpu_m", "frontend_available_cpu_m"]
    ].min(axis=1)
    out["max_assigned_mem_util"] = out[
        ["db_mem_util", "backend_mem_util", "frontend_mem_util"]
    ].max(axis=1)
    out["min_assigned_available_mem_mi"] = out[
        ["db_available_mem_mi", "backend_available_mem_mi", "frontend_available_mem_mi"]
    ].min(axis=1)

    # Hypothesis 3: Topological co-location flags & pod spread (4 features)
    db_be = (out["db_node"] == out["backend_node"]).astype(int)
    be_fe = (out["backend_node"] == out["frontend_node"]).astype(int)
    db_fe = (out["db_node"] == out["frontend_node"]).astype(int)

    out["is_db_backend_colocated"] = db_be
    out["is_backend_frontend_colocated"] = be_fe
    out["is_db_frontend_colocated"] = db_fe
    # Pairwise equality sums: 0 -> spread 3, 1 -> spread 2, 3 -> spread 1
    out["pod_spread_count"] = np.select(
        [db_be + be_fe + db_fe == 3, db_be + be_fe + db_fe == 1],
        [1, 2],
        default=3,
    )

    # Hypothesis 4: Zero-based co-location x load interaction pressure (6 features)
    db_extra = db_be + db_fe
    be_extra = db_be + be_fe
    fe_extra = db_fe + be_fe

    out["db_colocation_cpu_pressure"] = db_extra * out["db_cpu_util"]
    out["backend_colocation_cpu_pressure"] = be_extra * out["backend_cpu_util"]
    out["frontend_colocation_cpu_pressure"] = fe_extra * out["frontend_cpu_util"]

    out["db_colocation_mem_pressure"] = db_extra * out["db_mem_util"]
    out["backend_colocation_mem_pressure"] = be_extra * out["backend_mem_util"]
    out["frontend_colocation_mem_pressure"] = fe_extra * out["frontend_mem_util"]

    return out


def get_feature_columns(level: str, include_raw: bool = True) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for a given ablation level ('B0'..'B4')."""
    if level not in ABLATION_LEVELS:
        raise ValueError(f"Unknown level '{level}'. Choose from {list(ABLATION_LEVELS.keys())}.")
    num_cols = (RAW_NUM_COLS if include_raw else []) + ABLATION_LEVELS[level]
    cat_cols = RAW_CAT_COLS
    return num_cols, cat_cols
