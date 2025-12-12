"""
feature_discovery.py

Analyze which supplementary columns are correlated with:
- false negatives (FN)
- other errors

Assumes you have:
- outputs/predicted_targets_by_play.csv  (model output)
- train/supplementary_data.csv           (extra play-level metadata)
"""

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr


# ----------------------------------------------------
# 1. Load and merge data
# ----------------------------------------------------
def load_data(pred_csv: str, supp_csv: str) -> pd.DataFrame:
    # Model predictions
    pred = pd.read_csv(pred_csv)

    # Supplementary play-level data (from "train" folder)
    supp = pd.read_csv(supp_csv)

    # Clean up keys
    for df in (pred, supp):
        df["game_id"] = df["game_id"].astype(str)
        df["play_id"] = df["play_id"].astype(str)

    # Merge predictions (player-level) with supplementary (play-level)
    merged = pred.merge(
        supp,
        on=["game_id", "play_id"],
        how="left",
        validate="many_to_one"  # many players ↔ one play row
    )

    return merged


# ----------------------------------------------------
# 2. Ensure predicted_target exists
# ----------------------------------------------------
def ensure_predicted_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    If 'predicted_target' column is missing, reconstruct it by:
    - grouping by game_id + play_id
    - marking the row with max target_prob as the predicted target
    """
    if "predicted_target" in df.columns:
        return df

    if "target_prob" not in df.columns:
        raise ValueError(
            "Neither 'predicted_target' nor 'target_prob' found in predictions.\n"
            "Predictions file must contain at least 'target_prob' so we can derive 'predicted_target'."
        )

    print("No 'predicted_target' column found; reconstructing from 'target_prob'...")

    df = df.copy()
    df["predicted_target"] = False

    df["game_play"] = df["game_id"] + "_" + df["play_id"]
    for gp, idxs in df.groupby("game_play").groups.items():
        g = df.loc[idxs]
        best_idx = g["target_prob"].idxmax()
        df.loc[best_idx, "predicted_target"] = True

    df = df.drop(columns=["game_play"])
    return df


# ----------------------------------------------------
# 3. Add TP / FP / FN / TN labels
# ----------------------------------------------------
def add_confusion_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Requires:
      - is_target (0/1)
      - predicted_target (bool)
    """
    if "is_target" not in df.columns:
        raise ValueError(
            "'is_target' column not found in predictions.\n"
            "Make sure your predicted_targets_by_play.csv includes the ground truth label."
        )

    if "predicted_target" not in df.columns:
        raise ValueError(
            "'predicted_target' column missing even after reconstruction. "
            "Check ensure_predicted_target logic."
        )

    df = df.copy()
    df["TP"] = ((df["predicted_target"] == True) & (df["is_target"] == 1)).astype(int)
    df["FP"] = ((df["predicted_target"] == True) & (df["is_target"] == 0)).astype(int)
    df["FN"] = ((df["predicted_target"] == False) & (df["is_target"] == 1)).astype(int)
    df["TN"] = ((df["predicted_target"] == False) & (df["is_target"] == 0)).astype(int)
    return df


# ----------------------------------------------------
# 4. Numeric correlations with false negatives
# ----------------------------------------------------
def evaluate_numeric_features(df: pd.DataFrame, numeric_cols) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        if not np.issubdtype(df[col].dtype, np.number):
            continue

        # drop NaNs to avoid issues
        valid = df[["FN", col]].dropna()
        if valid[col].nunique() < 2:
            continue

        corr, p = pointbiserialr(valid["FN"], valid[col])
        rows.append({"column": col, "corr_with_FN": corr, "p_value": p})

    return pd.DataFrame(rows)


# ----------------------------------------------------
# 5. Main
# ----------------------------------------------------
def main():
    # Adjust paths here to match your directory:
    # - predictions in outputs/
    # - supplementary in train/
    pred_file = "outputs/predicted_targets_by_play.csv"
    supp_file = "train/supplementary_data.csv"

    print(f"Loading predictions from: {pred_file}")
    print(f"Loading supplementary data from: {supp_file}")

    df = load_data(pred_file, supp_file)

    print("Columns in merged df:")
    print(df.columns.tolist())

    # Ensure predicted_target exists
    df = ensure_predicted_target(df)

    # Add confusion labels
    df = add_confusion_labels(df)

    print("\nConfusion counts:")
    print(df[["TP", "FP", "FN", "TN"]].sum())

    # Example numeric columns to test – adjust as needed
    numeric_cols = [
        "yards_to_go",
        "yardline_number",
        "pre_snap_home_score",
        "pre_snap_visitor_score",
        "pre_snap_home_team_win_probability",
        "pre_snap_visitor_team_win_probability",
        "defenders_in_the_box",
        "dropback_distance",
    ]

    corr_df = evaluate_numeric_features(df, numeric_cols)
    corr_df = corr_df.sort_values("corr_with_FN", ascending=False)

    out_path = "outputs/numeric_feature_scores.csv"
    corr_df.to_csv(out_path, index=False)

    print(f"\nSaved numeric FN correlations to {out_path}")
    print("\nTop numeric predictors of FN:")
    print(corr_df.head(10))


if __name__ == "__main__":
    main()
