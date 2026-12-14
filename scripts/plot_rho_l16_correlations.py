"""Plot saved L16 correlation tables; does not retrain or use external tests."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


M6 = ["num_points", "rate_idx", "score_q50", "score_entropy",
      "score_max", "score_std", "candidate_ratio"]


def heatmap(values, rows, columns, title, destination, figsize):
    values = np.asarray(values, dtype=float)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.ma.masked_invalid(values), vmin=-1, vmax=1,
                   cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    if len(columns) == 7:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for (i, j), value in np.ndenumerate(values):
        label = f"{value:+.2f}" if np.isfinite(value) else "N/A"
        ax.text(j, i, label, ha="center", va="center",
                color="white" if abs(value) > .65 else "#202020",
                fontsize=9 if len(rows) > 10 else 10)
    ax.set_title(title, fontsize=14, pad=16)
    fig.colorbar(im, ax=ax, label="Spearman correlation", shrink=.8)
    fig.supxlabel("L16 training collection: 42,070 block-rate samples, 5 sequences.\n"
                  "Correlation does not establish causality. N/A: constant feature.",
                  fontsize=9)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(destination.with_suffix("." + extension), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path(
        "results/topk_block_dataset_l16_v1/feature_analysis"))
    args = parser.parse_args()
    out = args.input_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    with (args.input_dir / "rho_correlations_overall_and_by_rate.csv").open() as f:
        records = list(csv.DictReader(f))
    lookup = {r["feature"]: r for r in records}

    def target_values(features):
        return [[float(lookup[name][col]) if lookup[name][col] else np.nan
                 for col in ["spearman", "R0", "R1", "R2", "R3", "R4"]]
                for name in features]

    columns = ["Overall", "R0", "R1", "R2", "R3", "R4"]
    heatmap(target_values(M6), M6, columns,
            "Model features vs. rho label — latent 16",
            out / "m6_rho_by_rate", (10, 6))
    features = [r["feature"] for r in records]
    heatmap(target_values(features), features, columns,
            "All collected features vs. rho label — latent 16",
            out / "all_features_rho_by_rate", (11, 15))
    with (args.input_dir / "feature_redundancy_spearman.csv").open() as f:
        matrix = {r[""]: r for r in csv.DictReader(f)}
    heatmap([[float(matrix[a][b]) for b in M6] for a in M6], M6, M6,
            "Relationships between model features — latent 16",
            out / "m6_feature_redundancy", (11, 8))
    (out / "README.md").write_text(
        "# L16 correlation figures\n\n"
        "These figures visualize the existing CSV tables in the parent directory; "
        "no model was retrained and no external test data were used.\n\n"
        "- `m6_rho_by_rate`: seven model features against rho_label, overall and within rate.\n"
        "- `all_features_rho_by_rate`: all 35 features against rho_label.\n"
        "- `m6_feature_redundancy`: pairwise relationships between the seven model features.\n\n"
        "Each figure is available as PNG, SVG and PDF. Red is positive, blue negative; "
        "gray N/A means the feature is constant in that group. Overall coefficients "
        "pool blocks and rates, so inspect within-rate values too. High correlation "
        "does not establish causality or an optimal feature subset.\n\n"
        "Reproduce from repository root:\n"
        "```bash\nMPLCONFIGDIR=/tmp/rho_corr_mpl python scripts/plot_rho_l16_correlations.py\n```\n",
        encoding="utf-8")
    print(f"Saved 3 figures as PNG/SVG/PDF in {out}")


if __name__ == "__main__":
    main()
