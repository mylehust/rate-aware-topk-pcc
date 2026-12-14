#!/usr/bin/env python3
"""Step 2: leave-one-sequence-out rho prediction with compact features."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_GROUPS = {
    "M6_score_q50_entropy": [
        "num_points", "rate_idx", "score_q50", "score_entropy",
        "score_max", "score_std", "candidate_ratio",
    ],
    "M7_no_entropy": [
        "num_points", "rate_idx", "score_q50", "score_max",
        "score_std", "candidate_ratio",
    ],
}


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if np.unique(y_true).size > 1 else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--per_rate", action="store_true",
                    help="Train independent models for each rate, excluding rate_idx from features.")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    for col in set(sum(FEATURE_GROUPS.values(), [])) | {"rho_label", "rate_idx"}:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["pc_name", "rho_label", "rate_idx"])

    models = {
        "ridge": lambda: make_pipeline(
            StandardScaler(), Ridge(alpha=10.0)
        ),
        "extratrees": lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=10, max_features=0.8,
            random_state=0, n_jobs=-1,
        ),
    }

    metric_rows = []
    prediction_rows = []
    sequences = sorted(df["pc_name"].unique())
    for group_name, requested_features in FEATURE_GROUPS.items():
        features = [f for f in requested_features if f in df.columns]
        if args.per_rate:
            features.remove("rate_idx")
        for model_name, make_model in models.items():
            rates = sorted(df["rate_idx"].unique()) if args.per_rate else [None]
            for rate, holdout in ((r, s) for r in rates for s in sequences):
                subset = df[df["rate_idx"] == rate] if rate is not None else df
                train = subset[subset["pc_name"] != holdout].dropna(subset=features + ["rho_label"])
                test = subset[subset["pc_name"] == holdout].dropna(subset=features + ["rho_label"])
                if train.empty or test.empty:
                    continue
                model = make_model()
                model.fit(train[features], train["rho_label"])
                pred = np.clip(model.predict(test[features]), 0.01, 10.0)
                truth = test["rho_label"].to_numpy(float)
                scores = evaluate(truth, pred)
                # A simple rho=1 fallback is important for nearly constant Soldier.
                baseline = evaluate(truth, np.ones_like(truth))
                metric_rows.append({
                    "training_rate": int(rate) if rate is not None else "all",
                    "feature_group": group_name,
                    "model": model_name,
                    "holdout_sequence": holdout,
                    "n_train": len(train),
                    "n_test": len(test),
                    "rho_mae": scores["mae"],
                    "rho_rmse": scores["rmse"],
                    "rho_r2": scores["r2"],
                    "rho1_baseline_mae": baseline["mae"],
                    "features": " ".join(features),
                })
                for row, yhat in zip(test[["pc_name", "block_id", "rate_idx", "rho_label"]].to_dict("records"), pred):
                    prediction_rows.append({
                        "training_rate": int(rate) if rate is not None else "all",
                        "feature_group": group_name,
                        "model": model_name,
                        "holdout_sequence": holdout,
                        **row,
                        "rho_pred": float(yhat),
                        "abs_error": float(abs(row["rho_label"] - yhat)),
                    })
                print(f"{group_name} {model_name} rate={rate} holdout={holdout}: MAE={scores['mae']:.4f}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    metrics.to_csv(os.path.join(args.out_dir, "rho_step2_leave_one_sequence_out.csv"), index=False)
    predictions.to_csv(os.path.join(args.out_dir, "rho_step2_predictions.csv"), index=False)

    summary = metrics.groupby(["feature_group", "model"], as_index=False).agg(
        mean_mae=("rho_mae", "mean"),
        mean_rmse=("rho_rmse", "mean"),
        mean_r2=("rho_r2", "mean"),
        mean_rho1_baseline_mae=("rho1_baseline_mae", "mean"),
    )
    summary.to_csv(os.path.join(args.out_dir, "rho_step2_summary.csv"), index=False)
    if args.per_rate:
        by_rate = metrics.groupby(["feature_group", "model", "training_rate"], as_index=False).agg(
            mean_mae=("rho_mae", "mean"), mean_rmse=("rho_rmse", "mean"),
            mean_rho1_baseline_mae=("rho1_baseline_mae", "mean"),
        )
        by_rate.to_csv(os.path.join(args.out_dir, "rho_step2_summary_by_rate.csv"), index=False)

    with open(os.path.join(args.out_dir, "README_step2.md"), "w") as f:
        f.write("# Step 2: rho prediction\n\n")
        f.write("Evaluation uses leave-one-sequence-out validation. Each held-out sequence is never used for training.\n\n")
        if args.per_rate:
            f.write("Independent models are trained for each rate R0-R4. rate_idx is excluded from features because it is constant within a rate.\n\n")
        f.write("Models are fitted for cross-validation only; no deployment model is saved.\n\n")
        f.write("`rho=1` is included as a fallback baseline, especially for Soldier where rho is nearly constant.\n")

    print(summary.to_string(index=False))
    print(f"\nWrote: {args.out_dir}")


if __name__ == "__main__":
    main()
