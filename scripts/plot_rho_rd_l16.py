#!/usr/bin/env python3
"""Export measured L16 RD points, PCHIP curves, and matching BD annotations."""
import argparse
from pathlib import Path
import sys
import html

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compute_bd_sweep import bj_delta

GROUPS = {
    'loso': ('LOSO on development sequences', Path('results/rho_direct_l16'), [
        'EPFL_vox13', 'Facade_00009_vox12', 'Shiva_00035_vox12',
        'boxer_viewdep_vox12', 'soldier_vox10_0690']),
    'external': ('Independent external test', Path('results/rho_external_l16'), [
        'RWT70 – StMichael', 'RWT130 – Bouquet', 'Thaidancer_viewdep_vox12',
        'CITIUSP_vox13', 'House_without_roof_00057_vox12']),
}
SHORT = {'EPFL_vox13': 'EPFL', 'Facade_00009_vox12': 'Facade',
         'Shiva_00035_vox12': 'Shiva', 'boxer_viewdep_vox12': 'Boxer',
         'soldier_vox10_0690': 'Soldier', 'RWT70 – StMichael': 'StMichael',
         'RWT130 – Bouquet': 'Bouquet', 'Thaidancer_viewdep_vox12': 'Thaidancer',
         'CITIUSP_vox13': 'CITIUSP', 'House_without_roof_00057_vox12': 'House'}
STYLES = {
    'baseline': dict(color='#1764ab', linestyle='-', marker='o', label='Baseline search'),
    'rho_l16': dict(color='#d95117', linestyle='--', marker='s', label='Direct rho model'),
}


def save(fig, path):
    for extension in ['png', 'svg', 'pdf']:
        fig.savefig(path.with_suffix('.'+extension), dpi=190, bbox_inches='tight', facecolor='white')


def curves(data, dataset, metric):
    result = {}
    for experiment in STYLES:
        rows = data[(data.dataset == dataset) & (data.experiment == experiment)].sort_values('rate')
        if rows[metric].isna().all():
            return None
        if len(rows) != 5 or set(rows.rate) != set(range(5)):
            raise ValueError(f'Expected R0-R4: {dataset}, {experiment}')
        x, y = rows.bpp.to_numpy(float), rows[metric].to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not (x > 0).all():
            raise ValueError(f'Nonfinite RD curve: {dataset}')
        if not (np.diff(x) > 0).all() or not (np.diff(y) > 0).all():
            raise ValueError(f'BD-Rate requires monotonic RD points: {dataset}')
        result[experiment] = (x, y)
    return result


def bd_values(points):
    base_x, base_y = points['baseline']
    test_x, test_y = points['rho_l16']
    out = dict(bpp_overlap_min=max(base_x.min(), test_x.min()),
               bpp_overlap_max=min(base_x.max(), test_x.max()),
               psnr_overlap_min=max(base_y.min(), test_y.min()),
               psnr_overlap_max=min(base_y.max(), test_y.max()))
    for key, mode in [('bd_rate_percent', 1), ('bd_psnr_db', 0)]:
        try:
            out[key] = bj_delta(base_x, base_y, test_x, test_y, mode)
            out[key+'_status'] = 'ok'
        except ValueError as exc:
            out[key] = np.nan
            out[key+'_status'] = str(exc)
    return out


def plot_panel(ax, points, bd, dataset, dimension, xscale, title=None):
    for experiment, style in STYLES.items():
        x, y = points[experiment]
        grid = np.geomspace(x.min(), x.max(), 350)
        # Forward interpolation matches the BD-PSNR curve: PSNR versus ln(bpp).
        line = PchipInterpolator(np.log(x), y)(np.log(grid))
        ax.plot(grid, line, color=style['color'], linestyle=style['linestyle'], linewidth=1.9)
        ax.plot(x, y, linestyle='none', color=style['color'], marker=style['marker'],
                markersize=5.4, markerfacecolor='white' if experiment == 'baseline' else style['color'],
                markeredgewidth=1.1, zorder=4)
    for rate, (x, y_base, y_model) in enumerate(zip(points['baseline'][0], points['baseline'][1], points['rho_l16'][1])):
        ax.annotate(f'R{rate}', (x, min(y_base, y_model)), xytext=(0, -13),
                    textcoords='offset points', ha='center', fontsize=8, color='#444444')
    rate_text = f"{bd['bd_rate_percent']:+.2f}%" if np.isfinite(bd['bd_rate_percent']) else 'N/A (no PSNR overlap)'
    quality_text = f"{bd['bd_psnr_db']:+.3f} dB" if np.isfinite(bd['bd_psnr_db']) else 'N/A'
    ax.text(.97, .04, f'BD-Rate: {rate_text}\nBD-PSNR: {quality_text}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.4,
            bbox=dict(boxstyle='round,pad=.35', facecolor='white', edgecolor='#d2d7dd', alpha=.94))
    ax.set_title(title or SHORT[dataset], fontsize=12, fontweight='bold', loc='left')
    ax.set_xlabel('Bitrate (bits per input point, bpp)', fontsize=9)
    ax.set_ylabel(f'{dimension.upper()} symmetric PSNR (dB)', fontsize=9)
    ax.set_xscale(xscale)
    ax.margins(x=.07, y=.19)
    ax.grid(True, color='#d9dfe6', linewidth=.65, alpha=.8)
    ax.tick_params(labelsize=8)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out_dir', type=Path, default=Path('results/rho_rd_plots_l16'))
    ap.add_argument('--xscale', choices=['linear', 'log'], default='linear')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.labelcolor': '#26313d', 'text.color': '#26313d'})
    handles = [Line2D([0], [0], **dict(style, linewidth=1.9, markersize=5)) for style in STYLES.values()]
    all_points, records, cached = [], [], {}
    for group, (label, root, names) in GROUPS.items():
        data = pd.read_csv(root/'metrics_d1d2.csv')
        data = data[data.status == 'ok']
        if data.duplicated(['experiment', 'dataset', 'rate']).any():
            raise ValueError('Duplicate metric rows')
        for dimension in ['d1', 'd2']:
            metric = f'{dimension}_psnr_sym'
            available = []
            for name in names:
                points = curves(data, name, metric)
                if points is None:
                    records.append(dict(group=group, dataset=name, metric=dimension,
                        bd_rate_percent=np.nan, bd_psnr_db=np.nan,
                        bd_rate_percent_status='missing normals / metric', bd_psnr_db_status='missing normals / metric'))
                    continue
                bd = bd_values(points)
                records.append(dict(group=group, dataset=name, metric=dimension, **bd))
                cached[group, name, dimension] = (points, bd)
                available.append(name)
                for experiment, (x, y) in points.items():
                    for rate, (bpp, psnr) in enumerate(zip(x, y)):
                        all_points.append(dict(group=group, dataset=name, metric=dimension,
                            experiment=experiment, rate=rate, bpp=bpp, psnr_db=psnr))
                directory = args.out_dir/group
                directory.mkdir(exist_ok=True)
                fig, ax = plt.subplots(figsize=(7.2, 5.2), layout='constrained')
                plot_panel(ax, points, bd, name, dimension, args.xscale,
                           title=f'{SHORT[name]} — {dimension.upper()} | {label}')
                ax.legend(handles=handles, loc='upper left', fontsize=9, framealpha=.94)
                save(fig, directory/f'{SHORT[name]}_{dimension}')
                plt.close(fig)
            ncols = 2
            nrows = int(np.ceil(len(available)/ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(13.6, 4.1*nrows), squeeze=False)
            fig.subplots_adjust(top=1-.9/(4.1*nrows), bottom=.75/(4.1*nrows), hspace=.45, wspace=.24)
            for ax, name in zip(axes.flat, available):
                plot_panel(ax, *cached[group, name, dimension], name, dimension, args.xscale)
            for ax in list(axes.flat)[len(available):]:
                ax.axis('off')
            fig.suptitle(f'L16 rate-distortion curves — {label} — {dimension.upper()}', fontsize=15, fontweight='bold', y=.99)
            fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.965), ncol=2, frameon=False)
            fig.text(.5,.012,'Markers: measured R0–R4. Lines: PCHIP in ln(bpp). BD metrics use overlapping domains; no extrapolation.',
                     ha='center', fontsize=9)
            save(fig, args.out_dir/f'{group}_{dimension}')
            plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(14, 20))
    fig.subplots_adjust(top=.94, bottom=.04, hspace=.47, wspace=.24)
    for col, (group, (label, _, names)) in enumerate(GROUPS.items()):
        for row, name in enumerate(names):
            plot_panel(axes[row,col], *cached[group, name, 'd1'], name, 'd1', args.xscale,
                       title=f'{SHORT[name]} | {"LOSO" if group == "loso" else "External test"}')
    fig.suptitle('L16 D1 rate-distortion comparison — all 10 sequences', fontsize=17, fontweight='bold', y=.992)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.976), ncol=2, frameon=False)
    fig.text(.5,.01,'Left: a different LOSO model for each sequence. Right: one frozen all-five model on independent external sequences.',
             ha='center', fontsize=9)
    save(fig, args.out_dir/'all_d1')
    plt.close(fig)
    pd.DataFrame(records).to_csv(args.out_dir/'bd_annotations.csv', index=False)
    pd.DataFrame(all_points).to_csv(args.out_dir/'rd_points.csv', index=False)
    # External annotations must agree with the previously reported BD values.
    prior = pd.read_csv('results/rho_external_l16/bd_comparison.csv').set_index('dataset')
    for record in records:
        if record['group'] != 'external' or record['dataset'] not in prior.index:
            continue
        for key, suffix in [('bd_rate_percent', 'bd_rate_percent'), ('bd_psnr_db', 'bd_psnr_db')]:
            value = prior.loc[record['dataset'], record['metric']+'_'+suffix]
            if pd.notna(value):
                if not np.isclose(record[key], value, atol=1e-6, rtol=0):
                    raise AssertionError('Plot BD annotation differs from reported BD metric')
    body = ['<!doctype html><meta charset="utf-8"><title>L16 RD curves</title>',
            '<style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:0 20px;color:#26313d}img{width:100%;height:auto}a{color:#1764ab}section{margin:40px 0}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>',
            '<h1>L16: bpp–PSNR comparison</h1><p>Higher PSNR at the same bpp, or lower bpp at the same PSNR, is better. Blue: baseline search. Orange: direct rho model.</p>',
            '<p>Markers are measured R0–R4; curves use PCHIP versus ln(bpp). BD-Rate and BD-PSNR integrate only over common domains. Positive BD-Rate and negative BD-PSNR indicate worse RD performance.</p>',
            '<p>LOSO and independent external tests use different model splits and are presented separately. Missing D2 means normals were unavailable. Soldier LOSO has no common PSNR range, so its BD-Rate is undefined; BD-PSNR can still be computed over common bpp.</p>']
    for stem in ['external_d1', 'external_d2', 'loso_d1', 'loso_d2', 'all_d1']:
        body.append(f'<section><h2>{stem}</h2><a href="{stem}.svg">SVG</a> · <a href="{stem}.pdf">PDF</a><a href="{stem}.png"><img src="{stem}.png" alt="{stem}"></a></section>')
    body.append('<h2>Individual plots</h2><ul>')
    for (group, name, dimension) in cached:
        stem = f'{group}/{SHORT[name]}_{dimension}'
        body.append(f'<li>{html.escape(name)} ({group}, {dimension.upper()}): <a href="{stem}.png">PNG</a> · <a href="{stem}.svg">SVG</a> · <a href="{stem}.pdf">PDF</a></li>')
    body.append('</ul><p><a href="rd_points.csv">Measured points CSV</a> · <a href="bd_annotations.csv">BD values and overlap intervals CSV</a></p>')
    (args.out_dir/'index.html').write_text('\n'.join(body))
    (args.out_dir/'README.md').write_text(
        '# L16 RD plots\n\nOpen index.html for all plots, or the standalone PNG/SVG/PDF files. '
        'external_* covers independent test sequences; loso_* covers the five development sequences under LOSO. '
        'all_d1 presents both groups side by side. Each dataset also has its own plot.\n\n'
        'Curves: PCHIP of symmetric PSNR versus natural-log bpp through the actual five measured points. '
        'Axes show actual bpp (linear by default). BD-PSNR uses this forward interpolation; '
        'BD-Rate uses PCHIP of log bpp versus PSNR. Only common domains are integrated, with no extrapolation. '
        'The two BD calculations therefore use different overlap intervals. '
        'Soldier LOSO has no overlapping PSNR range: its BD-Rate is N/A, not extrapolated. '
        'Datasets without normals have no D2 plot. '
        'All finite external BD annotations are checked against the previously reported values.\n\n'
        'rd_points.csv contains plotted measurements; bd_annotations.csv contains coefficients, status and overlap bounds.\n')
    print(f'Exported {len(cached)} individual plots, 5 overview plots, PNG/SVG/PDF, and HTML index to {args.out_dir}')
    print(pd.DataFrame(records)[['group','dataset','metric','bd_rate_percent','bd_psnr_db']].to_string(index=False))


if __name__ == '__main__':
    main()
