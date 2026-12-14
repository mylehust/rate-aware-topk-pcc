#!/usr/bin/env python3
"""Diagnostic plots for Top-K feature-rho relationships.

The plots are intentionally dependency-light and written as SVG files:
- scatter colored by rate
- scatter colored by sequence
- scatter colored by rate after filtering 1 < rho < 10
- 2D density heatmap
- LOWESS-like trend by rate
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

RATE_COLORS = {
    0: "#4477AA",
    1: "#228833",
    2: "#CCBB44",
    3: "#EE6677",
    4: "#AA3377",
}

SEQ_COLORS = [
    "#4477AA",
    "#228833",
    "#CC6677",
    "#AA3377",
    "#BBBB44",
    "#66CCEE",
    "#EE7733",
    "#000000",
]


def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def label(feature):
    return FEATURE_LABELS.get(feature, feature)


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


def draw_axes(lines, left, right, top, bottom, x_min, x_max, y_min, y_max, x_label, y_label, width, height):
    for tick in range(0, int(np.ceil(y_max)) + 1):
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
    lines.append(f'<text x="{(left + right) / 2 - 72:.1f}" y="{height - 38}">{esc(x_label)}</text>')
    lines.append(
        f'<text x="20" y="{(top + bottom) / 2:.1f}" '
        f'transform="rotate(-90 20 {(top + bottom) / 2:.1f})">{esc(y_label)}</text>'
    )


def draw_scatter(df, feature, out_path, color_col, title_suffix, max_points=12000, rho_filter=None):
    plot = df[["pc_name", "rate_idx", feature, "rho_label"]].dropna().copy()
    if rho_filter == "middle":
        plot = plot[(plot["rho_label"] > 1.0) & (plot["rho_label"] < 10.0)]
    if max_points and len(plot) > max_points:
        plot = plot.sample(max_points, random_state=0)

    width, height = 1040, 700
    left, right, top, bottom = 95, 820, 78, 585
    x_min, x_max = quantile_limits(plot[feature].to_numpy(float))
    y_min, y_max = 0.0, max(10.0, float(plot["rho_label"].max()) if len(plot) else 10.0)

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="28" y="30">{esc(label(feature))} vs rho_label {esc(title_suffix)}</text>')
    lines.append('<text class="subtitle" x="28" y="52">Each dot is one block-rate sample. Use this plot to inspect clusters and outliers.</text>')
    draw_axes(lines, left, right, top, bottom, x_min, x_max, y_min, y_max, feature, "rho_label = K / N", width, height)

    if color_col == "rate_idx":
        color_map = {r: RATE_COLORS.get(int(r), "#666666") for r in sorted(plot["rate_idx"].unique())}
        legend_title = "rate"
        legend_items = [(r, f"R{int(r)}") for r in sorted(plot["rate_idx"].unique())]
    else:
        seqs = sorted(plot["pc_name"].unique())
        color_map = {seq: SEQ_COLORS[i % len(SEQ_COLORS)] for i, seq in enumerate(seqs)}
        legend_title = "sequence"
        legend_items = [(seq, seq) for seq in seqs]

    for _, row in plot.iterrows():
        key = row[color_col]
        x = scale(row[feature], x_min, x_max, left, right)
        y = scale(row["rho_label"], y_min, y_max, bottom, top)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="{color_map[key]}" opacity="0.22"/>')

    lx, ly = 845, 96
    lines.append(f'<text x="{lx}" y="{ly - 18}" font-weight="700">{esc(legend_title)}</text>')
    for i, (key, name) in enumerate(legend_items):
        y = ly + i * 22
        lines.append(f'<circle cx="{lx}" cy="{y}" r="5" fill="{color_map[key]}" opacity="0.8"/>')
        lines.append(f'<text x="{lx + 14}" y="{y + 4}" font-size="10">{esc(name)}</text>')
    lines.append(f'<text class="subtitle" x="28" y="{height - 14}">points shown: {len(plot)}</text>')
    write_svg(out_path, lines)


def draw_density(df, feature, out_path, x_bins=54, y_bins=42):
    plot = df[[feature, "rho_label"]].dropna().copy()
    width, height = 940, 680
    left, right, top, bottom = 95, 820, 78, 585
    x_min, x_max = quantile_limits(plot[feature].to_numpy(float))
    y_min, y_max = 0.0, max(10.0, float(plot["rho_label"].max()) if len(plot) else 10.0)
    hist, x_edges, y_edges = np.histogram2d(
        plot[feature].to_numpy(float),
        plot["rho_label"].to_numpy(float),
        bins=[x_bins, y_bins],
        range=[[x_min, x_max], [y_min, y_max]],
    )
    max_count = max(1.0, np.log1p(hist.max()))

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="28" y="30">Density plot: {esc(label(feature))} vs rho_label</text>')
    lines.append('<text class="subtitle" x="28" y="52">Darker cells mean more block-rate samples. This reduces overplotting from thousands of dots.</text>')
    draw_axes(lines, left, right, top, bottom, x_min, x_max, y_min, y_max, feature, "rho_label = K / N", width, height)

    for ix in range(x_bins):
        for iy in range(y_bins):
            c = hist[ix, iy]
            if c <= 0:
                continue
            alpha = 0.12 + 0.88 * np.log1p(c) / max_count
            x0 = scale(x_edges[ix], x_min, x_max, left, right)
            x1 = scale(x_edges[ix + 1], x_min, x_max, left, right)
            y0 = scale(y_edges[iy], y_min, y_max, bottom, top)
            y1 = scale(y_edges[iy + 1], y_min, y_max, bottom, top)
            x = min(x0, x1)
            y = min(y0, y1)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{abs(x1-x0)+0.5:.1f}" height="{abs(y1-y0)+0.5:.1f}" fill="#225EA8" opacity="{alpha:.3f}"/>')
    write_svg(out_path, lines)


def lowess_points(x, y, frac=0.22, grid_n=80):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 20 or np.unique(x).size < 4:
        return [], []
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    grid = np.quantile(x, np.linspace(0.02, 0.98, grid_n))
    k = max(12, int(np.ceil(frac * len(x))))
    ys = []
    for x0 in grid:
        dist = np.abs(x - x0)
        idx = np.argpartition(dist, min(k, len(dist)-1))[:k]
        dmax = dist[idx].max()
        if dmax <= 0:
            ys.append(float(np.median(y[idx])))
            continue
        u = dist[idx] / dmax
        w = (1 - u ** 3) ** 3
        X = np.column_stack([np.ones(len(idx)), x[idx] - x0])
        try:
            beta = np.linalg.lstsq(X * w[:, None], y[idx] * w, rcond=None)[0]
            ys.append(float(beta[0]))
        except np.linalg.LinAlgError:
            ys.append(float(np.average(y[idx], weights=w)))
    return grid.tolist(), ys


def draw_lowess_by_rate(df, feature, out_path):
    plot = df[["rate_idx", feature, "rho_label"]].dropna().copy()
    width, height = 940, 680
    left, right, top, bottom = 95, 780, 78, 585
    x_min, x_max = quantile_limits(plot[feature].to_numpy(float))
    y_min, y_max = 0.0, max(10.0, float(plot["rho_label"].max()) if len(plot) else 10.0)
    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="28" y="30">LOWESS trend by rate: {esc(label(feature))} vs rho_label</text>')
    lines.append('<text class="subtitle" x="28" y="52">Smoothed trend lines help inspect nonlinear feature-rho relations per rate.</text>')
    draw_axes(lines, left, right, top, bottom, x_min, x_max, y_min, y_max, feature, "rho_label = K / N", width, height)

    for rate in sorted(plot["rate_idx"].unique()):
        sub = plot[plot["rate_idx"] == rate]
        xs, ys = lowess_points(sub[feature], sub["rho_label"])
        if len(xs) < 2:
            continue
        color = RATE_COLORS.get(int(rate), "#666666")
        points = []
        for x_raw, y_raw in zip(xs, ys):
            x = scale(x_raw, x_min, x_max, left, right)
            y = scale(y_raw, y_min, y_max, bottom, top)
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.6" opacity="0.9"/>')

    lx, ly = 805, 96
    lines.append(f'<text x="{lx}" y="{ly - 18}" font-weight="700">rate</text>')
    for i, rate in enumerate(sorted(plot["rate_idx"].unique())):
        color = RATE_COLORS.get(int(rate), "#666666")
        y = ly + i * 24
        lines.append(f'<line x1="{lx}" y1="{y}" x2="{lx + 22}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="{lx + 30}" y="{y + 4}">R{int(rate)}</text>')
    write_svg(out_path, lines)


def write_index(out_dir, files):
    html = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Top-K diagnostics</title>",
        "<style>body{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#222} img{max-width:100%;border:1px solid #ddd;margin:10px 0 32px}</style>",
        "</head><body><h1>Top-K feature-rho diagnostics</h1>",
        "<p>Each scatter dot is one block-rate sample. Density plots reduce overplotting. LOWESS lines show nonlinear trends by rate.</p>",
    ]
    for title, filename in files:
        html.append(f"<h2>{esc(title)}</h2><img src='{esc(filename)}'>")
    html.append("</body></html>")
    with open(os.path.join(out_dir, "topk_diagnostics.html"), "w") as f:
        f.write("\n".join(html))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/topk_block_dataset_v1/all_blocks.csv")
    parser.add_argument("--out_dir", default="results/topk_block_dataset_v1/diagnostic_plots")
    parser.add_argument("--max_points", type=int, default=12000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    for col in ["rate_idx", "rho_label", *FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["rate_idx", "rho_label"])

    index_files = []
    for feature in FEATURES:
        outputs = [
            ("scatter by rate", f"{feature}_scatter_by_rate.svg"),
            ("scatter by sequence", f"{feature}_scatter_by_sequence.svg"),
            ("scatter by rate, 1 < rho < 10", f"{feature}_scatter_by_rate_midrho.svg"),
            ("density plot", f"{feature}_density.svg"),
            ("LOWESS trend by rate", f"{feature}_lowess_by_rate.svg"),
        ]
        draw_scatter(df, feature, os.path.join(args.out_dir, outputs[0][1]), "rate_idx", "(colored by rate)", max_points=args.max_points)
        draw_scatter(df, feature, os.path.join(args.out_dir, outputs[1][1]), "pc_name", "(colored by sequence)", max_points=args.max_points)
        draw_scatter(df, feature, os.path.join(args.out_dir, outputs[2][1]), "rate_idx", "(colored by rate, 1 < rho < 10)", max_points=args.max_points, rho_filter="middle")
        draw_density(df, feature, os.path.join(args.out_dir, outputs[3][1]))
        draw_lowess_by_rate(df, feature, os.path.join(args.out_dir, outputs[4][1]))
        for kind, filename in outputs:
            index_files.append((f"{feature}: {kind}", filename))
            print(os.path.join(args.out_dir, filename))
    write_index(args.out_dir, index_files)
    print(os.path.join(args.out_dir, "topk_diagnostics.html"))


if __name__ == "__main__":
    main()
