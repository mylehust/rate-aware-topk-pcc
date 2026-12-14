"""Plot CPU-only five-split validation, after validation completes."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1] / 'results/rho_thaidancer_partial_stability_l16'
summary = pd.read_csv(root / 'summary_by_rate.csv')
all_results = pd.read_csv(root / 'comparison_all_splits.csv')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
for name, label, marker, color, offset in [
    ('original_model', 'Original ExtraTrees', 'o', '#1769aa', -.035),
    ('partial_train_model', 'ExtraTrees + 10% Thaidancer', 's', '#d85812', .035)]:
    curve = summary[summary.method.eq(name)].sort_values('rate')
    individual = all_results[all_results.method.eq(name)]
    for seed, g in individual.groupby('seed'):
        axes[0].scatter(g.rate+offset, g.delta_vs_baseline_db, s=12, color=color, alpha=.3)
    axes[0].errorbar(curve.rate+offset, curve.delta_vs_baseline_db_mean,
        yerr=curve.delta_vs_baseline_db_std, marker=marker, color=color, capsize=4, label=label)
    axes[1].errorbar(curve.rate+offset, curve.median_relative_error_percent_mean,
        yerr=curve.median_relative_error_percent_std, marker=marker, color=color, capsize=4, label=label)
axes[0].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[0].set_ylabel('D1 symmetric PSNR minus baseline (dB)')
axes[0].set_title('Exact held-out NN; faint dots = individual splits')
axes[1].set_ylabel('Median absolute relative rho error (%)')
axes[1].set_title('Per-split medians, then mean across splits')
axes[0].legend(fontsize=8)
for ax in axes:
    ax.set_xticks(range(5), [f'R{i}' for i in range(5)])
    ax.set_xlabel('Rate')
    ax.grid(alpha=.25)
fig.suptitle('10% spatial adaptation: mean ± sample std over 5 fixed splits\nOverlapping splits of one content; error bars are not confidence intervals', fontsize=11)
for suffix in ['png', 'pdf', 'svg']:
    fig.savefig(root / f'stability_comparison.{suffix}', dpi=180)
plt.close(fig)
