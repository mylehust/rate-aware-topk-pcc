#!/usr/bin/env python3
"""Plot raw scatter relations between score features and Top-K rho labels.

Each dot is one block-rate sample: (feature value, rho_label).
The script writes SVG files plus a small HTML index.
"""

import argparse
import os

import numpy as np
import pandas as pd


FEATURES = ["score_q50", "score_entropy", "score_min", "score_max"]

FEATURE_LABELS = {
    "score_q50": "score_q50: median candidate confidence score",
    "score_entropy": "score_entropy: entropy of candidate confidence scores",
    "score_min": "score_min: minimum candidate confidence score",
    "score_max": "score_max: maximum candidate confidence score",
}

COLORS = {
    0: "#4477AA",
    1: "#228833",
    2: "#CCBB44",
    3: "#EE6677",
    4: "#AA3377",
}


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def scale(v, vmin, vmax, omin, omax):
    if vmax <= vmin:
        return (omin + omax) / 2.0
    return omin + (float(v) - vmin) * (omax - omin) / (vmax - vmin)


def quantile_limits(values, q_low=0.005, q_high=0.995):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    lo, hi = np.quantile(values, [q_low, q_high])
    if hi <= lo:
        lo = float(np.min(values))
        hi = float(np.max(values))
    if hi <= lo:
        hi = lo + 1.0
    pad = 0.03 * (hi - lo)
    return float(lo - pad), float(hi + pad)


def svg_header(width, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,Helvetica,sans-serif;font-size:12px;fill:#222}",
        ".title{font-size:18px;font-weight:700}",
        ".subtitle{font-size:12px;fill:#444}",
        ".axis{stroke:#222;stroke-width:1}",
        ".grid{stroke:#ddd;stroke-width:1}",
        "</style>",
    ]


def write_svg(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines + ["</svg>\n"]))


def draw_scatter(df, feature, out_path, max_points=None, seed=0):
    plot_df = df[["pc_name", "rate_idx", feature, "rho_label"]].dropna().copy()
    if max_points and len(plot_df) > max_points:
        plot_df = plot_df.sample(max_points, random_state=seed)

    width, height = 980, 680
    left, right, top, bottom = 95, 820, 78, 585
    x_min, x_max = quantile_limits(plot_df[feature].to_numpy(float))
    y_min, y_max = 0.0, max(10.0, float(plot_df["rho_label"].max()))

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="28" y="30">{esc(FEATURE_LABELS.get(feature, feature))} vs rho_label</text>')
    lines.append(
        '<text class="subtitle" x="28" y="52">'
        'Each dot is one block at one rate. X = feature value, Y = rho_label selected by oracle Top-K search.'
        '</text>'
    )

    # Grid and axes.
    for tick in range(0, int(np.ceil(y_max)) + 1, 1):
        if tick % 2 != 0:
            continue
        y = scale(tick, y_min, y_max, bottom, top)
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
        lines.append(f'<text x="{left - 34}" y="{y + 4:.1f}">{tick}</text>')
    for i in range(6):
        value = x_min + i * (x_max - x_min) / 5.0
        x = scale(value, x_min, x_max, left, right)
        lines.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"/>')
        lines.append(f'<text x="{x - 22:.1f}" y="{bottom + 20}">{value:.3g}</text>')

    lines.append(f'<line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')
    lines.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>')

    # Draw points.
    for _, row in plot_df.iterrows():
        rate = int(row["rate_idx"])
        x = scale(row[feature], x_min, x_max, left, right)
        y = scale(row["rho_label"], y_min, y_max, bottom, top)
        color = COLORS.get(rate, "#666666")
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.7" fill="{color}" opacity="0.23"/>')

    # Axis labels.
    lines.append(f'<text x="{(left + right) / 2 - 65:.1f}" y="{height - 38}">{esc(feature)}</text>')
    lines.append(
        f'<text x="20" y="{(top + bottom) / 2:.1f}" '
        f'transform="rotate(-90 20 {(top + bottom) / 2:.1f})">rho_label = K / N</text>'
    )

    # Legend.
    lx, ly = 850, 100
    lines.append(f'<text x="{lx}" y="{ly - 20}" font-weight="700">rate</text>')
    for i, rate in enumerate(sorted(plot_df["rate_idx"].unique())):
        color = COLORS.get(int(rate), "#666666")
        y = ly + i * 24
        lines.append(f'<circle cx="{lx}" cy="{y}" r="5" fill="{color}" opacity="0.75"/>')
        lines.append(f'<text x="{lx + 14}" y="{y + 4}">R{int(rate)}</text>')

    # Notes.
    lines.append(f'<text class="subtitle" x="28" y="{height - 14}">points shown: {len(plot_df)}; x-limits use 0.5%-99.5% quantiles to reduce extreme-value compression.</text>')

    write_svg(out_path, lines)


def write_index(out_dir, feature_files):
    html = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'><title>Top-K rho scatter plots</title>",
        "<style>body{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#222} img{max-width:100%;border:1px solid #ddd;margin:12px 0 28px}</style>",
        "</head><body>",
        "<h1>Top-K rho scatter plots</h1>",
        "<p>Each dot is one block at one rate. X is the selected score feature; Y is <code>rho_label</code>.</p>",
    ]
    for feature, filename in feature_files:
        html.append(f"<h2>{esc(feature)}</h2>")
        html.append(f"<img src='{esc(filename)}' alt='{esc(feature)} scatter'>")
    html.append("</body></html>")
    with open(os.path.join(out_dir, "scatter_score_features_vs_rho.html"), "w") as f:
        f.write("\n".join(html))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/topk_block_dataset_v1/all_blocks.csv")
    parser.add_argument("--out_dir", default="results/topk_block_dataset_v1/scatter_plots")
    parser.add_argument("--max_points", type=int, default=0, help="0 means use all points.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    for col in ["rate_idx", "rho_label", *FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["rate_idx", "rho_label"])

    feature_files = []
    max_points = args.max_points if args.max_points > 0 else None
    for feature in FEATURES:
        filename = f"scatter_{feature}_vs_rho_label.svg"
        out_path = os.path.join(args.out_dir, filename)
        draw_scatter(df, feature, out_path, max_points=max_points, seed=args.seed)
        feature_files.append((feature, filename))
        print(out_path)
    write_index(args.out_dir, feature_files)
    print(os.path.join(args.out_dir, "scatter_score_features_vs_rho.html"))


if __name__ == "__main__":
    main()
