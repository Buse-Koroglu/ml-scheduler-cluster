import pandas as pd
import numpy as np

# ==============================================================================
# 1. LOAD RAW DATA & CHECK COMPLETENESS
# ==============================================================================
df_raw = pd.read_csv("data/raw/dataset_raw.csv")
print(f"[1/4] Raw dataset loaded: {len(df_raw)} rows, {df_raw.shape[1]} columns.")

expected_per_round = 64
min_round, max_round = int(df_raw["round_id"].min()), int(df_raw["round_id"].max())
expected_round_ids = set(range(min_round, max_round + 1))
present_round_ids = set(df_raw["round_id"].unique())
missing_round_ids = sorted(expected_round_ids - present_round_ids)

total_expected_rounds = len(expected_round_ids)
expected_total_rows = total_expected_rounds * expected_per_round

print(f"      Round range: {min_round} - {max_round} (Total {total_expected_rounds} rounds)")
print(f"      Expected total rows ({total_expected_rounds} x 64): {expected_total_rows}")
print(f"      Missing row difference: {expected_total_rows - len(df_raw)} rows")

print("\n--- Missing Rows & Dropped Rounds Analysis ---")
if missing_round_ids:
    print(f"  * Completely missing rounds: {missing_round_ids}")
else:
    print("  * No completely missing rounds (at least 1 record exists per round).")

round_counts_raw = df_raw["round_id"].value_counts().sort_index()
incomplete_rounds = round_counts_raw[round_counts_raw < expected_per_round]

if incomplete_rounds.empty:
    print("  * No incomplete rounds found.")
else:
    for r_id, count in incomplete_rounds.items():
        print(f"  * round_id {r_id}: {count}/64 rows present ({expected_per_round - count} missing)")

# ==============================================================================
# 2. FILTER ANOMALIES & DROP REDUNDANT FEATURES
# ==============================================================================
print("\n[2/4] Filtering anomalies and dropping non-informative columns...")

cond_timeout = df_raw["status"] == "timeout"
cond_low_outlier = (~cond_timeout) & (df_raw["response_time_sec"] < 1.0)
cond_other_bad_status = (df_raw["status"] != "success") & (~cond_timeout)

anomaly_mask = cond_timeout | cond_low_outlier | cond_other_bad_status

# Separate timeouts and anomalies with explicit reason labels
df_anomalies = df_raw[anomaly_mask].copy()
df_anomalies["anomaly_reason"] = np.select(
    [cond_timeout[anomaly_mask], cond_low_outlier[anomaly_mask], cond_other_bad_status[anomaly_mask]],
    ["timeout_status", "low_outlier_rt_below_1s", "other_non_success_status"],
    default="unknown"
)

print(f"      - Timeout rows (status == 'timeout'): {cond_timeout.sum()}")
print(f"      - Low outlier rows (response_time_sec < 1.0s): {cond_low_outlier.sum()}")
if cond_other_bad_status.sum() > 0:
    print(f"      - Other non-success statuses: {cond_other_bad_status.sum()}")
print(f"      -> Total separated anomaly/timeout rows: {len(df_anomalies)}")

# Keep valid records and remove constant, target-leakage, or metadata columns
df_clean = df_raw[~anomaly_mask].copy()

cols_to_drop = [
    "timestamp", "status",
    "w1_cpu_cap", "w1_mem_cap", "w1_stress",
    "w2_cpu_cap", "w2_mem_cap", "w2_stress",
    "w3_cpu_cap", "w3_mem_cap", "w3_stress",
    "w4_cpu_cap", "w4_mem_cap", "w4_stress"
]
existing_drop_cols = [c for c in cols_to_drop if c in df_clean.columns]
df_clean.drop(columns=existing_drop_cols, inplace=True)

print(f"      -> Dropped columns ({len(existing_drop_cols)}): {existing_drop_cols}")
print(f"      -> Cleaned dataset shape: {len(df_clean)} rows, {df_clean.shape[1]} columns.")
print(f"      -> Remaining features for modeling: {list(df_clean.columns)}")

# ==============================================================================
# 3. POST-CLEANING SANITY CHECKS & ASSERTIONS
# ==============================================================================
print("\n[3/4] Running post-cleaning sanity checks...")

# Check remaining row distribution across rounds
round_counts_clean = df_clean["round_id"].value_counts().sort_index()
print("\n--- Post-Cleaning Round Row Distribution ---")
print(f"  * Active rounds: {len(round_counts_clean)}")
print(f"  * Rows per round -> min: {round_counts_clean.min()} | median: {round_counts_clean.median():.1f} | max: {round_counts_clean.max()}")

# Verify balanced placement distribution across worker nodes (~25% each)
print("\n--- Service Placement Balance Across Nodes ---")
node_cols = ["db_node", "backend_node", "frontend_node"]
for col in node_cols:
    dist = (df_clean[col].value_counts(normalize=True) * 100).round(2).sort_index()
    dist_str = " | ".join([f"{k}: {v}%" for k, v in dist.items()])
    print(f"  * {col:<14}: {dist_str}")
    assert dist.min() > 15.0, f"CRITICAL: Severe class imbalance detected in {col}! ({dist.to_dict()})"

# Ensure all 64 placement combinations remain represented
unique_combos = df_clean.groupby(node_cols).size()
num_combos = len(unique_combos)
print("\n--- Placement Combination Coverage ---")
print(f"  * Unique combinations present: {num_combos} / 64")
print(f"  * Min samples per combination: {unique_combos.min()} (combo: {unique_combos.idxmin()})")
print(f"  * Max samples per combination: {unique_combos.max()} (combo: {unique_combos.idxmax()})")

assert num_combos == 64, f"CRITICAL: Expected 64 combinations, but found {num_combos}!"
assert df_clean.isna().sum().sum() == 0, "CRITICAL: NaN values detected in cleaned dataset!"

# ==============================================================================
# 4. EXPORT DATASETS
# ==============================================================================
print("\n[4/4] All sanity checks passed successfully!")
df_clean.to_csv("data/processed/dataset_clean.csv", index=False)
df_anomalies.to_csv("data/processed/timeouts_and_anomalies.csv", index=False)

print("      -> Saved 'data/processed/dataset_clean.csv'.")
print("      -> Saved 'data/processed/timeouts_and_anomalies.csv'.")
print("      Next step: GroupShuffleSplit (grouped by round_id) and ColumnTransformer preprocessing.")
