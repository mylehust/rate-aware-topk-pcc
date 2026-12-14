#!/usr/bin/env python3
"""Find redundant Top-K input features before regression training."""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


FEATURES = [
    "num_points", "rate_idx", "num_candidates", "candidate_ratio",
    "score_mean", "score_std", "score_min", "score_max",
    "score_q25", "score_q50", "score_q75", "score_q90", "score_q99",
    "score_entropy", "score_top10_mean", "score_top10_gap",
    "density", "occupancy_entropy", "local_density_variance",
    "linearity", "planarity", "scattering", "surface_variation", "anisotropy",
]

STARTER = [
    "num_points", "rate_idx", "score_q50", "score_entropy",
    "score_max", "score_std", "candidate_ratio",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.90)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    features = [c for c in FEATURES if c in df.columns]
    numeric = df[features].apply(pd.to_numeric, errors="coerce")

    pearson = numeric.corr(method="pearson")
    spearman = numeric.corr(method="spearman")
    pearson.to_csv(os.path.join(args.out_dir, "feature_correlation_pearson.csv"))
    spearman.to_csv(os.path.join(args.out_dir, "feature_correlation_spearman.csv"))

    pairs = []
    for i, left in enumerate(features):
        for right in features[i + 1:]:
            p = pearson.loc[left, right]
            s = spearman.loc[left, right]
            if max(abs(p), abs(s)) >= args.threshold:
                pairs.append({
                    "feature_a": left,
                    "feature_b": right,
                    "pearson": p,
                    "spearman": s,
                    "max_abs_correlation": max(abs(p), abs(s)),
                })
    redundant = pd.DataFrame(pairs).sort_values("max_abs_correlation", ascending=False)
    redundant.to_csv(os.path.join(args.out_dir, "highly_correlated_feature_pairs.csv"), index=False)

    # The starter set is intentionally kept unchanged for the first model.
    pd.DataFrame({"feature": STARTER}).to_csv(
        os.path.join(args.out_dir, "starter_features_step2.csv"), index=False
    )

    fig, ax = plt.subplots(figsize=(14, 11))
    image = ax.imshow(spearman.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)), features, rotation=90)
    ax.set_yticks(range(len(features)), features)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Spearman correlation")
    ax.set_title("Spearman correlation between Top-K input features")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "feature_correlation_spearman.svg"), bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Feature Redundancy Analysis",
        "",
        f"Rows: {len(df)}; features analyzed: {len(features)}; threshold: |r| >= {args.threshold}",
        "",
        "The first regression model should use the predefined starter set rather than selecting features only from global rho correlation.",
        "",
        "Starter features for step 2:",
        "",
    ] + [f"- `{f}`" for f in STARTER]
    if len(redundant):
        lines += ["", "Highly correlated pairs:", ""]
        for _, row in redundant.iterrows():
            lines.append(f"- `{row['feature_a']}` vs `{row['feature_b']}`: Pearson={row['pearson']:.3f}, Spearman={row['spearman']:.3f}")
    else:
        lines += ["", "No feature pair exceeded the threshold."]
    with open(os.path.join(args.out_dir, "README_feature_redundancy.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"rows={len(df)} features={len(features)} high_corr_pairs={len(redundant)}")
    print(os.path.join(args.out_dir, "starter_features_step2.csv"))


if __name__ == "__main__":
    main()
