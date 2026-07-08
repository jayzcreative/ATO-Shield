# backend/src/features/shared_schema.py

import pandas as pd

# The only features that exist with genuinely equivalent meaning across both datasets.
# This is NOT used for primary training — each dataset trains its own model on its
# full feature set. This shared core is used only for cross-dataset generalization checks.
SHARED_CORE_COLUMNS = ["log_amount", "hour_of_day", "isFraud"]


def extract_shared_core(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Extracts the minimal shared feature set for cross-dataset generalization testing.

    Args:
        df: an already-engineered dataframe (output of engineer_paysim_features
            or engineer_ieee_features)
        dataset_name: label to tag rows with their source, useful when combining
            for comparison plots/reports
    """
    missing = [c for c in SHARED_CORE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing expected shared columns: {missing}")

    core = df[SHARED_CORE_COLUMNS].copy()
    core["source_dataset"] = dataset_name
    return core


def build_generalization_eval_set(paysim_df: pd.DataFrame, ieee_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines the shared-core slices of both datasets into one comparison table.
    Use this to report how a model trained on one dataset performs when scored
    against the other's shared-core features — this is your generalization test,
    not a training set.
    """
    paysim_core = extract_shared_core(paysim_df, "paysim")
    ieee_core = extract_shared_core(ieee_df, "ieee_cis")

    combined = pd.concat([paysim_core, ieee_core], ignore_index=True)
    return combined


if __name__ == "__main__":
    paysim = pd.read_csv("data/processed/paysim_no_leakage.csv")
    ieee = pd.read_csv("data/processed/ieee_engineered.csv")

    combined = build_generalization_eval_set(paysim, ieee)

    print("Combined shared-core shape:", combined.shape)
    print("\nFraud rate by source dataset:")
    print(combined.groupby("source_dataset")["isFraud"].mean() * 100)

    combined.to_csv("data/processed/shared_core_comparison.csv", index=False)
    print("\nSaved to data/processed/shared_core_comparison.csv")