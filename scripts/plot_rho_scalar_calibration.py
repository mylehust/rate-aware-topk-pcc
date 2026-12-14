"""Plot exact whole-cloud scalar diagnostic and approximate held-out adaptation."""
import os
import argparse
os.environ.setdefault('MPLCONFIGDIR','/tmp/rho_scalar_calibration_mpl')
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_scalar_calibration_l16'

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--global-only',action='store_true');args=parser.parse_args()
    if not args.global_only:assert (OUT/'COMPLETE.json').exists()
    data=pd.read_csv(OUT/'global_constant_c_rd.csv')
    fig,axes=plt.subplots(1,5,figsize=(16,3.8),layout='constrained')
    for (rate,g),ax in zip(data.groupby('rate'),axes):
        scan=g[g.method.str.startswith('c_')].sort_values('c');best=scan.loc[scan.psnr_sym.idxmax()]
        ax.plot(scan.c,scan.delta_vs_baseline_db,'o-',color='#1767ad',ms=4)
        ax.scatter([best.c],[best.delta_vs_baseline_db],color='#dc4f14',s=48,zorder=3)
        ax.axhline(0,color='#555',ls='--',lw=1);ax.grid(alpha=.2)
        ax.set(xlabel='Scalar c',title=f'R{rate}; best grid c={best.c:.2f}',xticks=[.90,.94,.98,1.])
    axes[0].set_ylabel('Exact whole-cloud D1 delta vs baseline (dB)')
    fig.suptitle('Constant-c diagnostic on ALL Thaidancer blocks — not held-out calibration',fontsize=13)
    save(fig,'constant_c_global_diagnostic')
    if args.global_only:return
    summary=pd.read_csv(OUT/'heldout_macro_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    methods={'direct':('Direct, uncorrected','#777'), 'adapt_common':('One fitted scalar','#1767ad'),'adapt_by_rate':('Five fitted rate scalars','#dc4f14')}
    for split,ax in zip(['random','spatial_guard1'],axes):
        for name,(label,color) in methods.items():
            g=summary[summary.split.eq(split)&summary.method.eq(name)].sort_values('fraction')
            ax.errorbar(g.fraction*100,g.delta_vs_baseline_mean_db,yerr=g.delta_vs_baseline_std_db,color=color,label=label,marker='o',capsize=3)
        ax.axhline(0,color='#333',lw=1,ls='--');ax.grid(alpha=.2)
        ax.set(title='Random split' if split=='random' else 'Spatial region + one-block guard',xlabel='Calibration blocks (%)',xticks=[2,5,10,20],ylabel='Held-out estimated D1 delta vs baseline (dB)')
        ax.legend(fontsize=8)
    fig.suptitle('20 repeats; mean ± standard deviation; block-MSE aggregate, not exact merged-cloud PSNR',fontsize=11)
    save(fig,'heldout_fraction_comparison')
    print('Saved scalar-calibration figures')

if __name__=='__main__':main()
