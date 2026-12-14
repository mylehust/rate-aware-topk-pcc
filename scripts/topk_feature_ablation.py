#!/usr/bin/env python3
"""Conditional correlation and leave-one-sequence-out feature ablation for Top-K."""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


BASE_FEATURES = ["num_points"]
RATE_FEATURES = ["num_points", "rate_idx"]
SCORE_FEATURES = [
    "num_points", "rate_idx",
    "num_candidates", "candidate_ratio",
    "score_mean", "score_std", "score_min", "score_max",
    "score_q25", "score_q50", "score_q75", "score_q90", "score_q99",
    "score_entropy", "score_top10_mean", "score_top10_gap",
]
GEOMETRY_FEATURES = [
    "num_points", "rate_idx",
    "density", "occupancy_entropy", "local_density_variance",
    "linearity", "planarity", "scattering", "surface_variation", "anisotropy",
    "nn_distance_mean", "nn_distance_std",
    "curvature_mean", "curvature_std",
    "roughness_mean", "roughness_std",
    "local_linearity_mean", "local_linearity_std",
    "local_planarity_mean", "local_planarity_std",
]
ALL_FEATURES = sorted(set(SCORE_FEATURES + GEOMETRY_FEATURES))
LEAKAGE_FEATURES = ["bpp_block"]

GROUPS = {
    "M1_N": BASE_FEATURES,
    "M2_N_rate": RATE_FEATURES,
    "M3_N_rate_score": SCORE_FEATURES,
    "M4_N_rate_geometry": GEOMETRY_FEATURES,
    "M5_N_rate_score_geometry": ALL_FEATURES,
}

CONDITIONAL_FEATURES = [
    "num_points", "num_candidates", "candidate_ratio",
    "score_q25", "score_q50", "score_max", "score_entropy", "score_std",
    "density", "local_density_variance", "linearity", "planarity",
    "curvature_mean", "roughness_mean", "nn_distance_mean",
    "local_linearity_mean", "local_planarity_mean",
]


def clean_dataframe(path):
    df = pd.read_csv(path)
    numeric_cols = sorted(set(sum(GROUPS.values(), []) + LEAKAGE_FEATURES + [
        "rho_label", "k_label", "label_psnr_gap", "policy_evals", "policy_psnr_loss",
    ]))
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["pc_name", "rate_idx", "rho_label", "policy_label"])
    return df


def corr_pair(x, y):
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
        return np.nan, np.nan, int(mask.sum())
    return (
        float(pearsonr(x[mask], y[mask]).statistic),
        float(spearmanr(x[mask], y[mask]).statistic),
        int(mask.sum()),
    )


def write_conditional_correlations(df, out_dir):
    rows = []

    def add_rows(condition_name, condition_value, sub):
        for feature in CONDITIONAL_FEATURES:
            if feature not in sub.columns:
                continue
            pearson, spearman, n = corr_pair(sub[feature], sub["rho_label"])
            rows.append({
                "condition": condition_name,
                "value": condition_value,
                "feature": feature,
                "target": "rho_label",
                "pearson": pearson,
                "spearman": spearman,
                "abs_spearman": abs(spearman) if np.isfinite(spearman) else np.nan,
                "n": n,
            })

    add_rows("all", "all", df)
    for rate, sub in df.groupby("rate_idx", sort=True):
        add_rows("rate", f"R{int(rate)}", sub)
    for pc, sub in df.groupby("pc_name", sort=True):
        add_rows("sequence", pc, sub)
    for (pc, rate), sub in df.groupby(["pc_name", "rate_idx"], sort=True):
        add_rows("sequence_rate", f"{pc}_R{int(rate)}", sub)

    n_bins = min(5, df["num_points"].nunique())
    if n_bins > 1:
        bins = pd.qcut(df["num_points"], q=n_bins, duplicates="drop")
        for b, sub in df.groupby(bins, observed=True):
            add_rows("N_bin", str(b), sub)

    out = pd.DataFrame(rows)
    out.sort_values(["condition", "value", "abs_spearman"], ascending=[True, True, False]).to_csv(
        os.path.join(out_dir, "conditional_correlations_rho.csv"), index=False
    )

    # Compact table: how stable key score correlations remain inside each rate.
    key = out[(out["condition"] == "rate") & (out["feature"].isin(["score_q25", "score_q50", "score_max", "score_entropy", "num_points"]))]
    key.sort_values(["value", "abs_spearman"], ascending=[True, False]).to_csv(
        os.path.join(out_dir, "conditional_correlations_by_rate_key_features.csv"), index=False
    )


def rmse(truth, pred):
    return float(np.sqrt(np.mean((truth - pred) ** 2)))


def run_regression_ablation(df, out_dir, include_leakage=False, random_state=0):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score

    groups = dict(GROUPS)
    if include_leakage:
        groups["M6_all_plus_bpp_leakage_check"] = sorted(set(ALL_FEATURES + LEAKAGE_FEATURES))

    rows = []
    pred_rows = []
    for holdout in sorted(df["pc_name"].unique()):
        train = df[df["pc_name"] != holdout]
        test = df[df["pc_name"] == holdout]
        for name, features in groups.items():
            features = [f for f in features if f in df.columns]
            train_clean = train.dropna(subset=features + ["rho_label"])
            test_clean = test.dropna(subset=features + ["rho_label"])
            if len(train_clean) == 0 or len(test_clean) == 0:
                continue
            model = RandomForestRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=-1,
            )
            model.fit(train_clean[features], train_clean["rho_label"])
            pred = np.clip(model.predict(test_clean[features]), 0.01, 10.0)
            truth = test_clean["rho_label"].to_numpy(float)
            rows.append({
                "task": "rho_regression",
                "holdout_sequence": holdout,
                "model": name,
                "features": " ".join(features),
                "n_train": len(train_clean),
                "n_test": len(test_clean),
                "rho_mae": float(mean_absolute_error(truth, pred)),
                "rho_rmse": rmse(truth, pred),
                "rho_r2": float(r2_score(truth, pred)),
            })
            for row, yhat in zip(test_clean[["pc_name", "rate_idx", "block_id", "rho_label"]].to_dict("records"), pred):
                pred_rows.append({
                    "holdout_sequence": holdout,
                    "model": name,
                    "pc_name": row["pc_name"],
                    "rate_idx": row["rate_idx"],
                    "block_id": row["block_id"],
                    "rho_label": row["rho_label"],
                    "rho_pred": float(yhat),
                })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "ablation_rho_leave_one_sequence_out.csv"), index=False)
    pd.DataFrame(pred_rows).to_csv(os.path.join(out_dir, "ablation_rho_predictions.csv"), index=False)


def run_policy_ablation(df, out_dir, include_leakage=False, random_state=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    groups = dict(GROUPS)
    if include_leakage:
        groups["M6_all_plus_bpp_leakage_check"] = sorted(set(ALL_FEATURES + LEAKAGE_FEATURES))

    rows = []
    for holdout in sorted(df["pc_name"].unique()):
        train = df[df["pc_name"] != holdout]
        test = df[df["pc_name"] == holdout]
        for name, features in groups.items():
            features = [f for f in features if f in df.columns]
            train_clean = train.dropna(subset=features + ["policy_label"])
            test_clean = test.dropna(subset=features + ["policy_label"])
            if len(train_clean) == 0 or len(test_clean) == 0:
                continue
            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
            model.fit(train_clean[features], train_clean["policy_label"].astype(str))
            pred = model.predict(test_clean[features])
            truth = test_clean["policy_label"].astype(str).to_numpy()
            rows.append({
                "task": "policy_classification",
                "holdout_sequence": holdout,
                "model": name,
                "features": " ".join(features),
                "n_train": len(train_clean),
                "n_test": len(test_clean),
                "accuracy": float(accuracy_score(truth, pred)),
                "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(truth, pred, average="weighted", zero_division=0)),
            })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "ablation_policy_leave_one_sequence_out.csv"), index=False)


def summarize_ablation(out_dir):
    lines = ["# Top-K Feature Ablation Summary", ""]

    cond_path = os.path.join(out_dir, "conditional_correlations_by_rate_key_features.csv")
    if os.path.exists(cond_path):
        cond = pd.read_csv(cond_path)
        lines += [
            "## Conditional Correlation",
            "",
            "This table checks whether score-rho correlation remains visible when each rate is analyzed separately.",
            "",
            "| rate | feature | Spearman with rho | n |",
            "| --- | --- | ---: | ---: |",
        ]
        for _, r in cond.iterrows():
            lines.append(f"| {r['value']} | {r['feature']} | {r['spearman']:.3f} | {int(r['n'])} |")
        lines.append("")

    reg_path = os.path.join(out_dir, "ablation_rho_leave_one_sequence_out.csv")
    if os.path.exists(reg_path):
        reg = pd.read_csv(reg_path)
        avg = reg.groupby("model", as_index=False).agg({
            "rho_mae": "mean",
            "rho_rmse": "mean",
            "rho_r2": "mean",
        }).sort_values("rho_mae")
        lines += [
            "## Leave-One-Sequence-Out rho Regression",
            "",
            "| model | mean rho MAE | mean rho RMSE | mean R2 |",
            "| --- | ---: | ---: | ---: |",
        ]
        for _, r in avg.iterrows():
            lines.append(f"| {r['model']} | {r['rho_mae']:.3f} | {r['rho_rmse']:.3f} | {r['rho_r2']:.3f} |")
        lines.append("")

    pol_path = os.path.join(out_dir, "ablation_policy_leave_one_sequence_out.csv")
    if os.path.exists(pol_path):
        pol = pd.read_csv(pol_path)
        avg = pol.groupby("model", as_index=False).agg({
            "accuracy": "mean",
            "macro_f1": "mean",
            "weighted_f1": "mean",
        }).sort_values("weighted_f1", ascending=False)
        lines += [
            "## Leave-One-Sequence-Out Policy Classification",
            "",
            "| model | mean accuracy | mean macro F1 | mean weighted F1 |",
            "| --- | ---: | ---: | ---: |",
        ]
        for _, r in avg.iterrows():
            lines.append(f"| {r['model']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['weighted_f1']:.3f} |")
        lines.append("")

    lines += [
        "## Feature Groups",
        "",
        "- `M1_N`: only input point count N.",
        "- `M2_N_rate`: N plus rate index.",
        "- `M3_N_rate_score`: N, rate, candidate count/ratio, and confidence-score distribution.",
        "- `M4_N_rate_geometry`: N, rate, and geometry descriptors.",
        "- `M5_N_rate_score_geometry`: score and geometry features together.",
        "",
        "`bpp_block` is excluded by default to avoid data-leakage concerns.",
        "",
    ]
    with open(os.path.join(out_dir, "README_ablation.md"), "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--include_bpp_leakage_check", action="store_true")
    parser.add_argument("--random_state", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = clean_dataframe(args.csv)
    write_conditional_correlations(df, args.out_dir)
    run_regression_ablation(df, args.out_dir, args.include_bpp_leakage_check, args.random_state)
    run_policy_ablation(df, args.out_dir, args.include_bpp_leakage_check, args.random_state)
    summarize_ablation(args.out_dir)
    print(args.out_dir)


if __name__ == "__main__":
    main()
