#!/usr/bin/env python3
"""Evaluate whether block geometry helps predict Top-K rho and K.

Each row is one block at one rate. The script reports raw and
N/rate-adjusted correlations, per-rate correlations, and geometry plots.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


GEOMETRY = [
    "density", "occupancy_entropy", "local_density_variance",
    "linearity", "planarity", "scattering", "surface_variation", "anisotropy",
    "nn_distance_mean", "nn_distance_std", "curvature_mean", "curvature_std",
    "roughness_mean", "roughness_std", "local_linearity_mean",
    "local_linearity_std", "local_planarity_mean", "local_planarity_std",
]
TARGETS = ["rho_label", "k_label", "label_psnr_gap"]


def corr(x, y):
    mask = x.notna() & y.notna()
    if mask.sum() < 3 or x[mask].nunique() < 2 or y[mask].nunique() < 2:
        return np.nan, np.nan, int(mask.sum())
    return (
        float(pearsonr(x[mask], y[mask]).statistic),
        float(spearmanr(x[mask], y[mask]).statistic),
        int(mask.sum()),
    )


def residualize(df, column, controls):
    """Remove a linear control effect, using one-hot rate and N."""
    cols = [c for c in controls if c in df.columns]
    work = df[[column] + cols].dropna()
    if len(work) < 3:
        return pd.Series(index=df.index, dtype=float)
    x = pd.get_dummies(work[cols], columns=["rate_idx"], drop_first=False, dtype=float)
    x.insert(0, "intercept", 1.0)
    x = x.to_numpy(float)
    y = work[column].to_numpy(float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = pd.Series(np.nan, index=df.index, dtype=float)
    residual.loc[work.index] = y - x @ beta
    return residual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    geometry = [c for c in GEOMETRY if c in df.columns]
    for c in geometry + TARGETS + ["num_points", "rate_idx"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 1. Raw and N/rate-adjusted correlation tables.
    rows = []
    for feature in geometry:
        for target in TARGETS:
            if target not in df:
                continue
            p, s, n = corr(df[feature], df[target])
            target_res = residualize(df, target, ["num_points", "rate_idx"])
            feature_res = residualize(df, feature, ["num_points", "rate_idx"])
            ap_, as_, an = corr(feature_res, target_res)
            rows.append({
                "feature": feature, "target": target,
                "pearson": p, "spearman": s, "n": n,
                "partial_pearson_controlling_N_rate": ap_,
                "partial_spearman_controlling_N_rate": as_,
                "partial_n": an,
            })
    overall = pd.DataFrame(rows).sort_values(["target", "partial_spearman_controlling_N_rate"], ascending=[True, False])
    overall.to_csv(os.path.join(args.out_dir, "geometry_correlations.csv"), index=False)

    # 2. Conditional correlation by rate. This avoids hiding rate effects.
    rows = []
    for rate, sub in df.groupby("rate_idx", sort=True):
        for feature in geometry:
            for target in ["rho_label", "k_label"]:
                if target not in sub:
                    continue
                p, s, n = corr(sub[feature], sub[target])
                rows.append({"rate": f"R{int(rate)}", "feature": feature,
                             "target": target, "pearson": p, "spearman": s, "n": n})
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "geometry_correlations_by_rate.csv"), index=False)

    # 3. Compact ranking by absolute adjusted correlation for rho.
    rank = overall[overall["target"] == "rho_label"].copy()
    rank["abs_partial_spearman"] = rank["partial_spearman_controlling_N_rate"].abs()
    rank.sort_values("abs_partial_spearman", ascending=False).to_csv(
        os.path.join(args.out_dir, "top_geometry_features_for_rho.csv"), index=False
    )

    # 4. One readable figure: geometry vs rho, colored by rate.
    plot_features = geometry[:]
    ncols = 2
    nrows = int(np.ceil(len(plot_features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), squeeze=False)
    colors = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, max(1, int(df["rate_idx"].nunique()))))
    for i, feature in enumerate(plot_features):
        ax = axes.flat[i]
        for rate, sub in df.groupby("rate_idx", sort=True):
            sub = sub[[feature, "rho_label"]].dropna()
            ax.scatter(sub[feature], sub["rho_label"], s=4, alpha=0.25,
                       color=colors[int(rate)], label=f"R{int(rate)}")
        ax.set_title(f"{feature} vs rho_label")
        ax.set_xlabel(feature)
        ax.set_ylabel("rho_label")
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(markerscale=3, fontsize=8)
    for ax in axes.flat[len(plot_features):]:
        ax.axis("off")
    fig.suptitle("Geometry features and selected Top-K rho", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "geometry_vs_rho_by_rate.svg"), bbox_inches="tight")
    plt.close(fig)

    # 5. Short report with the actual dataset scope and ablation interpretation.
    lines = [
        "# Geometry Evaluation",
        "",
        f"Rows: {len(df)}; sequences: {df['pc_name'].nunique()}; rates: {df['rate_idx'].nunique()}",
        f"Geometry columns available: {', '.join(geometry)}",
        "",
        "The primary target is `rho_label`, because K = round(num_points * rho).",
        "Raw correlations with `k_label` are partly induced by `num_points`; use the adjusted rho table to assess geometry beyond N and rate.",
        "",
        "Compare the existing ablation models:",
        "- M2_N_rate: N and rate only.",
        "- M4_N_rate_geometry: N, rate, and geometry.",
        "- M3_N_rate_score vs M5_N_rate_score_geometry: whether geometry adds information beyond confidence-score features.",
        "",
        "A useful positive result is lower leave-one-sequence-out rho MAE for M4 than M2, or for M5 than M3. If not, geometry is descriptive but not yet useful for prediction.",
    ]
    with open(os.path.join(args.out_dir, "README_geometry.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"geometry features available: {len(geometry)}")
    print(os.path.join(args.out_dir, "geometry_correlations.csv"))


if __name__ == "__main__":
    main()
