#!/usr/bin/env python3
"""
Train a Logistic Regression model to predict the targeted receiver (top-1 accuracy).

Input:  training_features_w01.csv (one row per offensive player per play)
Output: prints top-1 accuracy (train/test), and feature coefficient table.

Notes:
- Excludes identifier columns from features (game_id, play_id, nfl_id, player_name)
- Includes player position via one-hot encoding
- Handles NaNs via imputers inside the pipeline
- Evaluates the metric you care about: TOP-1 accuracy per play (argmax within play)
"""

import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


ID_COLS = ["game_id", "play_id", "nfl_id", "player_name"]
LABEL_COL = "is_target"


def top1_accuracy(df: pd.DataFrame, p: np.ndarray) -> float:
    """Compute top-1 accuracy per (game_id, play_id) by picking max probability row."""
    tmp = df[["game_id", "play_id", LABEL_COL]].copy()
    tmp["p"] = p
    # choose highest p in each play
    top1 = (
        tmp.sort_values("p", ascending=False)
           .groupby(["game_id", "play_id"], as_index=False)
           .head(1)
    )
    return float(top1[LABEL_COL].mean())


def build_pipeline(numeric_features, binary_features, categorical_features, C=1.0):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    binary_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("bin", binary_transformer, binary_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    clf = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=5000,
        C=C,
    )

    return Pipeline(steps=[("preprocess", preprocess), ("clf", clf)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="training_features_w01.csv",
                    help="Path to training_features_w01.csv")
    ap.add_argument("--test_size", type=float, default=0.2,
                    help="Fraction of games to reserve for test set (grouped by game_id).")
    ap.add_argument("--seed", type=int, default=7, help="Random seed.")
    ap.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Basic sanity checks
    for col in ["game_id", "play_id", "position", LABEL_COL]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Keep only rows with label present
    df = df.dropna(subset=[LABEL_COL]).copy()

    # Ensure label is int 0/1
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    # Define feature columns (exclude IDs + label)
    # You can add more features here later.
    numeric_features = [
        "dist_to_qb",
        "nearest_defender_dist",
        #"lane_def_perp_dist",
        #"down",
        #"yards_to_go",
        #"yardline_number",
        #"vel_proj_away_qb",
        #"abs_vel_proj",
        "vel_toward_qb",
        #"num_defenders_within_2yd",
    ]

    binary_features = [
#        "qb_facing_receiver",
#        "lane_def_between",
    ]

    categorical_features = [
        "position",
    ]


    # Keep only columns we need (plus IDs for evaluation grouping)
    keep = ID_COLS + ["position"] + numeric_features + binary_features + [LABEL_COL]
    missing = [c for c in keep if c not in df.columns]
    # It's OK if yardline_number isn't present; drop it from numeric_features.
    if "yardline_number" in missing:
        numeric_features = [c for c in numeric_features if c != "yardline_number"]
        keep = ID_COLS + ["position"] + numeric_features + binary_features + [LABEL_COL]
        missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"Your CSV is missing columns required by this script: {missing}")

    df = df[keep].copy()

    # Grouped split by game_id to reduce leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    groups = df["game_id"].astype(str).values
    train_idx, test_idx = next(gss.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    X_train = train_df[numeric_features + binary_features + categorical_features]
    y_train = train_df[LABEL_COL].values
    X_test = test_df[numeric_features + binary_features + categorical_features]
    y_test = test_df[LABEL_COL].values

    pipe = build_pipeline(numeric_features, binary_features, categorical_features, C=args.C)
    pipe.fit(X_train, y_train)

    # Predict probabilities
    p_train = pipe.predict_proba(X_train)[:, 1]
    p_test = pipe.predict_proba(X_test)[:, 1]

    # Report top-1 accuracy (your real metric)
    top1_train = top1_accuracy(train_df, p_train)
    top1_test = top1_accuracy(test_df, p_test)

    # Also report row-level metrics (secondary, optional)
    from sklearn.metrics import log_loss, roc_auc_score
    safe_auc = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else float("nan")

    print("\n=== Data ===")
    print(f"Rows: {len(df):,} | Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")
    print(f"Unique plays (train): {train_df[['game_id','play_id']].drop_duplicates().shape[0]:,}")
    print(f"Unique plays (test):  {test_df[['game_id','play_id']].drop_duplicates().shape[0]:,}")

    print("\n=== Metric (what you care about) ===")
    print(f"TOP-1 Accuracy (train): {top1_train:.4f}")
    print(f"TOP-1 Accuracy (test):  {top1_test:.4f}")

    print("\n=== Secondary diagnostics ===")
    print(f"Log Loss (test): {log_loss(y_test, p_test):.4f}")
    print(f"ROC AUC (test):  {safe_auc:.4f}")

    # Feature coefficient table (after preprocessing)
    preprocess = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["clf"]
    feature_names = preprocess.get_feature_names_out()
    coefs = clf.coef_[0]
    coef_df = (
        pd.DataFrame({"feature": feature_names, "coef": coefs, "abs_coef": np.abs(coefs)})
          .sort_values("abs_coef", ascending=False)
          .reset_index(drop=True)
    )

    print("\n=== Coefficients (magnitude ~ importance; interpret with care) ===")
    with pd.option_context("display.max_rows", 200, "display.max_colwidth", 80):
        print(coef_df.to_string(index=False))

    # Save coefficients alongside for convenience
    coef_out = "logreg_coefficients.csv"
    coef_df.to_csv(coef_out, index=False)
    print(f"\nSaved coefficient table: {coef_out}")


if __name__ == "__main__":
    main()
