"""Three-model Thaidancer RD illustration with explicit development/test scopes."""
from pathlib import Path
import html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/rho_thaidancer_partial_rd_l16'
points = pd.read_csv(OUT / 'rd_points.csv')
bd = pd.read_csv(OUT / 'bd_comparison.csv').set_index('method')
summary = pd.read_csv(ROOT / 'results/rho_thaidancer_partial_stability_l16/summary_by_rate.csv')
plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'svg.fonttype':'none',
                     'text.color':'#26313d', 'axes.labelcolor':'#26313d'})
STYLES = [
    ('baseline', 'Baseline search', '#1764ab', '-', 'o'),
    ('original_model', 'Original ExtraTrees', '#d95117', '--', 's'),
    ('partial_train_model', 'ExtraTrees + 10% Thaidancer', '#21834a', '-.', '^')]


def rd_panel(ax):
    for method, label, color, line, marker in STYLES:
        curve = points[points.method.eq(method)].sort_values('rate')
        assert len(curve) == 5
        x, y = curve.bpp.to_numpy(), curve.d1_psnr_sym.to_numpy()
        grid = np.geomspace(x.min(), x.max(), 350)
        ax.plot(grid, PchipInterpolator(np.log(x), y)(np.log(grid)), color=color, linestyle=line, linewidth=2, label=label)
        ax.plot(x, y, linestyle='none', color=color, marker=marker, markersize=6,
                markerfacecolor='white' if method=='baseline' else color, markeredgewidth=1.2, zorder=4)
    base = points[points.method.eq('baseline')].sort_values('rate')
    for row in base.itertuples():
        low = points[points.rate.eq(row.rate)].d1_psnr_sym.min()
        ax.annotate(f'R{row.rate}', (row.bpp, low), xytext=(0,-14), textcoords='offset points', ha='center', fontsize=9, color='#555')
    old, new = bd.loc['original_model'], bd.loc['partial_train_model']
    ax.text(.97,.04, f"Versus baseline — D1\nOriginal: BD-Rate {old.bd_rate_percent:+.2f}% | BD-PSNR {old.bd_psnr_db:+.3f} dB\n"
        f"+10% train: BD-Rate {new.bd_rate_percent:+.2f}% | BD-PSNR {new.bd_psnr_db:+.3f} dB",
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8.2,
        bbox=dict(boxstyle='round,pad=.45', facecolor='white', edgecolor='#d2d7dd', alpha=.95))
    ax.set_title('Thaidancer — D1 rate-distortion', loc='left', fontweight='bold')
    ax.set_xlabel('Bitrate (bits per input point, bpp)')
    ax.set_ylabel('D1 symmetric PSNR (dB)')
    ax.legend(loc='upper left', fontsize=8.5, framealpha=.95)
    ax.margins(x=.06, y=.16)


def held_panel(ax):
    for method, label, color, _, marker in STYLES[1:]:
        curve = summary[summary.method.eq(method)].sort_values('rate')
        ax.errorbar(curve.rate, curve.delta_vs_baseline_db_mean, yerr=curve.delta_vs_baseline_db_std,
                    color=color, marker=marker, linewidth=2, capsize=4, label=label)
    ax.axhline(0,color=STYLES[0][2],linestyle='--',linewidth=1,label='Baseline')
    ax.set_xticks(range(5),[f'R{i}' for i in range(5)])
    ax.set_xlabel('Rate')
    ax.set_ylabel('D1 PSNR minus baseline on held-out points (dB)')
    ax.set_title('Held-out blocks — 5 spatial splits',loc='left',fontweight='bold')
    ax.legend(loc='lower left',fontsize=8)
    ax.text(.03,.03, 'Mean ± sample std; overlapping splits of one content.', transform=ax.transAxes,
            fontsize=8,va='bottom',bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    # Keep note separate from the lower-left legend.
    ax.get_legend().set_bbox_to_anchor((.0,.10))
    ax.set_ylim(-1.2,.2)


def finish(fig, axes, name):
    for ax in axes:
        ax.grid(color='#d9dfe6',linewidth=.7,alpha=.8)
        for spine in ['top','right']:
            ax.spines[spine].set_visible(False)
    for suffix in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{suffix}',dpi=200,facecolor='white',bbox_inches='tight')
    plt.close(fig)


fig, ax = plt.subplots(figsize=(8.4,5.8))
fig.subplots_adjust(bottom=.21)
rd_panel(ax)
fig.text(.5,.055,'Development replay: full cloud includes 26 training blocks (10%); fixed seed 0.\n'
         'Markers: exact NN + serialized bitstream bpp. Lines: PCHIP in ln(bpp). Not a held-out RD test.',
         ha='center',fontsize=8.5)
finish(fig,[ax],'thaidancer_rd_comparison')

fig, axes = plt.subplots(1,2,figsize=(14.4,5.9))
fig.subplots_adjust(left=.06,right=.99,wspace=.23,bottom=.23,top=.91)
rd_panel(axes[0])
held_panel(axes[1])
fig.text(.5,.065,'Left: full-cloud development RD, fixed seed 0; includes training blocks. Right: test blocks only, five spatial splits.\n'
         'The two panels have different evaluation supports. BD metrics apply only to the left panel. CPU replay; no encode/decode timing measured.',
         ha='center',fontsize=9)
finish(fig,axes,'thaidancer_rd_and_heldout')

lines=['# Thaidancer: baseline, model cũ và model train thêm 10%','',
       'Model mới dùng cố định seed 0 của pilot, không chọn seed có điểm test tốt nhất. Train 42.070 mẫu cũ + 130 mẫu từ 26 block Thaidancer.',
       'RD toàn cloud có cả 26 block train và 44 block vùng đệm: đây là minh họa development, không phải đường RD test độc lập.',
       'D1 tính NN toàn cloud chính xác; bpp là kích thước bitstream gzip thật khi giữ payload neural và chỉ thay K. Không chạy neural codec/GPU lại.', '',
       '| Model | BD-Rate D1 so với baseline | BD-PSNR D1 |','|---|---:|---:|']
for method,label,_,_,_ in STYLES[1:]:
    row=bd.loc[method]
    lines.append(f'| {label} | {row.bd_rate_percent:+.3f}% | {row.bd_psnr_db:+.4f} dB |')
lines+=['','| Rate | Baseline D1 | Model cũ D1 | Train thêm D1 | ΔD1 mới − baseline |','|---|---:|---:|---:|---:|']
for rate,g in points.groupby('rate'):
    g=g.set_index('method')
    a,b,c=[g.loc[m,'d1_psnr_sym'] for m in ['baseline','original_model','partial_train_model']]
    lines.append(f'| R{rate} | {a:.4f} | {b:.4f} | {c:.4f} | {c-a:+.4f} |')
lines+=['','## Hình','',
    '- [RD ba đường — PNG](thaidancer_rd_comparison.png), [PDF](thaidancer_rd_comparison.pdf), [SVG](thaidancer_rd_comparison.svg).',
    '- [RD và kết quả trên phần giữ lại — PNG](thaidancer_rd_and_heldout.png), [PDF](thaidancer_rd_and_heldout.pdf).',
    '- [Kết quả test 5 phép chia theo vùng](../rho_thaidancer_partial_stability_l16/RESULTS.md).',
    '', 'Không gán bpp toàn cloud cho PSNR của phần test. Không báo encode/decode time từ replay. Không coi BD toàn cloud này là test trên dữ liệu chưa thấy.']
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Thaidancer RD adaptation</title>'
    '<style>body{font:16px system-ui;max-width:1450px;margin:30px auto;padding:0 20px}img{width:100%}p{line-height:1.5}</style>'
    '<h1>Thaidancer: baseline / model cũ / train thêm 10%</h1>'
    '<p>RD bên trái là toàn cloud và có chứa 26 block train, chỉ dùng minh họa development. '
    'Bên phải chỉ đánh giá block test qua 5 phép chia không gian. Không trộn hai phạm vi đánh giá.</p>'
    '<img src="thaidancer_rd_and_heldout.png" alt="RD and held-out quality comparison">'
    '<p><a href="thaidancer_rd_and_heldout.pdf">Tải PDF</a> · <a href="thaidancer_rd_comparison.pdf">RD riêng — PDF</a> · '
    '<a href="rd_points.csv">Điểm RD CSV</a> · <a href="bd_comparison.csv">BD CSV</a> · <a href="RESULTS.md">Báo cáo</a></p>')
print((OUT/'RESULTS.md').read_text())
