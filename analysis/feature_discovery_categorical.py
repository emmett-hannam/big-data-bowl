"""
feature_discovery_categorical.py

Analyze which CATEGORICAL supplementary/play-level variables
are associated with model false negatives (FN) and errors.

Requires:
- ./114239_nfl_competition_files_published_analytics_final/outputs/predicted_targets_by_play.csv
- ./114239_nfl_competition_files_published_analytics_final/train/supplementary_data.csv
"""

import os
import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from scipy.stats import chi2_contingency


# ----------------------------------------------------
# 1. Load and merge data
# ----------------------------------------------------
def load_data(pred_csv: str, supp_csv: str) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv)
    supp = pd.read_csv(supp_csv)

    # Ensure keys are strings
    for df in (pred, supp):
        df["game_id"] = df["game_id"].astype(str)
        df["play_id"] = df["play_id"].astype(str)

    merged = pred.merge(
        supp,
        on=["game_id", "play_id"],
        how="left",
        validate="many_to_one"  # many player rows -> one play row
    )

    return merged


# ----------------------------------------------------
# 2. Ensure predicted_target exists (rebuild if needed)
# ----------------------------------------------------
def ensure_predicted_target(df: pd.DataFrame) -> pd.DataFrame:
    if "predicted_target" in df.columns:
        return df

    if "target_prob" not in df.columns:
        raise ValueError(
            "Neither 'predicted_target' nor 'target_prob' found in predictions.\n"
            "predicted_targets_by_play.csv must contain at least 'target_prob'."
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
    if "is_target" not in df.columns:
        raise ValueError(
            "'is_target' column not found in predictions.\n"
            "Make sure predicted_targets_by_play.csv includes the ground truth label."
        )

    if "predicted_target" not in df.columns:
        raise ValueError(
            "'predicted_target' column missing even after reconstruction."
        )

    df = df.copy()
    df["TP"] = ((df["predicted_target"] == True) & (df["is_target"] == 1)).astype(int)
    df["FP"] = ((df["predicted_target"] == True) & (df["is_target"] == 0)).astype(int)
    df["FN"] = ((df["predicted_target"] == False) & (df["is_target"] == 1)).astype(int)
    df["TN"] = ((df["predicted_target"] == False) & (df["is_target"] == 0)).astype(int)
    return df


# ----------------------------------------------------
# 4. Categorical feature scoring (chi2 + MI + FN rate)
# ----------------------------------------------------
def analyze_categorical_feature(df: pd.DataFrame, col: str, max_categories: int = 50):
    """
    For one categorical column:
    - Compute chi2 test vs FN
    - Compute mutual information vs FN
    - Compute FN rate per category

    Returns:
      feature_score_row: dict of global stats for this feature
      fn_rates_df: per-category FN stats DataFrame
    """
    if col not in df.columns:
        print(f"  [skip] {col}: not in dataframe")
        return None, None

    series = df[col].astype("object")
    series = series.fillna("MISSING")
    n_unique = series.nunique()

    if n_unique < 2:
        print(f"  [skip] {col}: only {n_unique} unique value")
        return None, None

    if n_unique > max_categories:
        print(f"  [warn] {col}: {n_unique} unique values, clipping to top {max_categories} by count")
        top_cats = series.value_counts().index[:max_categories]
        series = series.where(series.isin(top_cats), other="OTHER")

    work_df = df.copy()
    work_df[col] = series

    # --- FN rate per category ---
    fn_group = (
        work_df
        .groupby(col)["FN"]
        .agg(fn_rate="mean", fn_count="sum", count="size")
        .reset_index()
        .sort_values("fn_rate", ascending=False)
    )
    fn_group.insert(0, "feature", col)

    # --- Chi-square test ---
    tbl = pd.crosstab(work_df[col], work_df["FN"])
    try:
        chi2, p, _, _ = chi2_contingency(tbl)
    except Exception as e:
        print(f"  [warn] {col}: chi2 failed: {e}")
        chi2, p = np.nan, np.nan

    # --- Mutual information ---
    # Factorize categories into integers
    codes, uniques = pd.factorize(series)
    X = codes.reshape(-1, 1)
    y = work_df["FN"].values

    try:
        mi = mutual_info_classif(X, y, discrete_features=True, random_state=42)
        mi_score = float(mi[0])
    except Exception as e:
        print(f"  [warn] {col}: MI failed: {e}")
        mi_score = np.nan

    feature_row = {
        "feature": col,
        "n_categories": int(n_unique),
        "chi2": chi2,
        "chi2_p_value": p,
        "mutual_info": mi_score,
        "max_fn_rate": fn_group["fn_rate"].max(),
        "max_fn_category": fn_group.loc[fn_group["fn_rate"].idxmax(), col],
    }

    return feature_row, fn_group


def analyze_categorical_features(df: pd.DataFrame, cat_cols):
    feature_rows = []
    per_category_rows = []

    print("\nAnalyzing categorical features vs FN...\n")

    for col in cat_cols:
        print(f"  -> {col}")
        feat_row, fn_rates = analyze_categorical_feature(df, col)
        if feat_row is not None:
            feature_rows.append(feat_row)
        if fn_rates is not None:
            per_category_rows.append(fn_rates)

    feature_scores = pd.DataFrame(feature_rows) if feature_rows else pd.DataFrame()
    if per_category_rows:
        fn_rates_all = pd.concat(per_category_rows, ignore_index=True)
    else:
        fn_rates_all = pd.DataFrame()

    return feature_scores, fn_rates_all


# ----------------------------------------------------
# 5. Main
# ----------------------------------------------------
def main():
    # Match target_model.py paths
    base_dir = ""#./114239_nfl_competition_files_published_analytics_final"
    train_dir = os.path.join(base_dir, "train")
    outputs_dir = os.path.join(base_dir, "outputs")
    os.makedirs(outputs_dir, exist_ok=True)

    pred_file = os.path.join(outputs_dir, "predicted_targets_by_play.csv")
    supp_file = os.path.join(train_dir, "supplementary_data.csv")

    print(f"Loading predictions from: {pred_file}")
    print(f"Loading supplementary data from: {supp_file}")

    df = load_data(pred_file, supp_file)
    df = ensure_predicted_target(df)
    df = add_confusion_labels(df)

    print("\nConfusion counts:")
    print(df[["TP", "FP", "FN", "TN"]].sum())

    # ------------------------------------------------
    # Categorical columns to analyze
    # You can add/remove columns here as needed
    # ------------------------------------------------
    cat_cols = [
        "offense_formation",
        "receiver_alignment",
        "route_of_targeted_receiver",
        "play_action",
        "dropback_type",
        "pass_location_type",
        "team_coverage_man_zone",
        "team_coverage_type",
        "pass_result",
        "pass_length",
        "possession_team",
        "defensive_team",
        "yardline_side",
        "quarter",
        "down",
    ]

    feature_scores, fn_rates_all = analyze_categorical_features(df, cat_cols)

    # Save global feature-level scores
    feature_scores = feature_scores.sort_values(
        ["mutual_info", "chi2"], ascending=False
    )

    cat_score_path = os.path.join(outputs_dir, "categorical_feature_scores.csv")
    feature_scores.to_csv(cat_score_path, index=False)
    print(f"\nSaved categorical feature scores to: {cat_score_path}")

    # Save per-category FN rates
    fn_rates_path = os.path.join(outputs_dir, "categorical_fn_rates.csv")
    fn_rates_all.to_csv(fn_rates_path, index=False)
    print(f"Saved per-category FN rates to: {fn_rates_path}")

    # Quick peek in console
    print("\nTop categorical features by mutual information:")
    print(feature_scores[["feature", "mutual_info", "chi2", "chi2_p_value"]].head(10))

    print("\nExample FN rates (head of per-category table):")
    print(fn_rates_all.head(15))


if __name__ == "__main__":
    main()
