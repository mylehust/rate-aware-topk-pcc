"""Plot the completed spatial partial-training pilot (no sklearn dependency)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1] / 'results/rho_thaidancer_partial_train_l16'
table = pd.read_csv(root / 'comparison.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for name, label, marker in [('original_model', 'Original ExtraTrees', 'o'),
                             ('partial_train_model', 'ExtraTrees + 10% Thaidancer', 's')]:
    curve = table[table.method.eq(name)].sort_values('rate')
    axes[0].plot(curve.rate, curve.delta_vs_baseline_db, marker=marker, label=label)
    axes[1].plot(curve.rate, curve.median_relative_error_percent, marker=marker, label=label)
axes[0].axhline(0, color='gray', linewidth=1, linestyle='--')
axes[0].set_ylabel('D1 symmetric PSNR minus baseline (dB)')
axes[1].set_ylabel('Median absolute relative rho error (%)')
for ax in axes:
    ax.set_xticks(range(5), [f'R{i}' for i in range(5)])
    ax.set_xlabel('Rate')
    ax.grid(alpha=.25)
axes[0].legend(fontsize=8)
fig.suptitle('Spatial pilot: 26 training / 191 held-out / 44 guard blocks')
for suffix in ['png', 'pdf']:
    fig.savefig(root / f'heldout_comparison.{suffix}', dpi=180)
plt.close(fig)
