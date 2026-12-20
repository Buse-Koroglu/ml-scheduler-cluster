from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def create_stratified_group_split(
    input_path: str = "data/processed/dataset_clean.csv",
    train_output_path: str = "data/processed/train.csv",
    test_output_path: str = "data/processed/test_locked.csv",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_path)

    # 1. Compute temporary cluster_cpu_utilization (no permanent column added to DataFrame)
    cluster_cpu_util = (
        df["w1_cpu_used_m"]
        + df["w2_cpu_used_m"]
        + df["w3_cpu_used_m"]
        + df["w4_cpu_used_m"]
    ) / 7500.0

    # 2. Compute a single mean CPU load per round_id and assign to q=4 equal bins (30 rounds each)
    round_means = cluster_cpu_util.groupby(df["round_id"]).mean()
    round_bins = pd.qcut(round_means, q=4, labels=[0, 1, 2, 3])
    temp_strata = df["round_id"].map(round_bins).astype(int)

    # 3. StratifiedGroupKFold (n_splits=5 -> 1 fold [20%] for Test, 4 folds [80%] for Train)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, temp_strata, groups=df["round_id"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # 4. Data leakage and integrity checks (Assertions)
    train_rounds = set(train_df["round_id"])
    test_rounds = set(test_df["round_id"])

    assert train_rounds.isdisjoint(test_rounds), "ERROR: Overlapping round_id groups found between Train and Test!"
    assert len(train_df) + len(test_df) == len(df), "ERROR: Total row count mismatch after split!"

    # 5. Save partitions (Test set remains locked until final model evaluation)
    Path(train_output_path).parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_output_path, index=False)
    test_df.to_csv(test_output_path, index=False)

    # 6. Verification report (evaluated strictly on input load distribution without inspecting target)
    train_bins = train_df["round_id"].map(round_bins)
    test_bins = test_df["round_id"].map(round_bins)

    print("=== SPLIT VERIFICATION REPORT ===")
    print(f"Total Data : {len(df):,} rows | {df['round_id'].nunique()} independent rounds")
    print(f"Train Set  : {len(train_df):,} rows ({len(train_df)/len(df):.1%}) | {len(train_rounds)} rounds")
    print(f"Test Set   : {len(test_df):,} rows ({len(test_df)/len(df):.1%}) | {len(test_rounds)} rounds")
    print(f"Overlap    : {len(train_rounds & test_rounds)} rounds (ZERO verified)\n")

    print("Round Distribution Across Load Quartiles (q=0..3):")
    summary = pd.DataFrame({
        "Train_Rounds": train_df.groupby(train_bins)["round_id"].nunique(),
        "Test_Rounds": test_df.groupby(test_bins)["round_id"].nunique(),
        "Train_Ratio": train_df.groupby(train_bins)["round_id"].nunique() / len(train_rounds),
        "Test_Ratio": test_df.groupby(test_bins)["round_id"].nunique() / len(test_rounds),
    })
    print(summary.to_string())

    return train_df, test_df


if __name__ == "__main__":
    create_stratified_group_split()
