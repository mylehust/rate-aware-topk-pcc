"""Figures for exact mixed-cloud calibration, with correct tuned reference."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rho_mixed_plots')
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]/'results/rho_mixed_calibration_l16'

def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    table=pd.read_csv(OUT/'bd_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    for split,ax in zip(['random','spatial_guard1'],axes):
        for method,label,color,offset in [('per_rate','One scalar per rate','#1767ad',-.2),('pooled_R234','R0/R1 separate; R2–R4 pooled','#dc4f14',.2)]:
            g=table[(table.split==split)&(table.method==method)].sort_values('fraction')
            ax.errorbar(g.fraction*100+offset,g.bd_rate_vs_tuned_mean,yerr=g.bd_rate_vs_tuned_std,label=label,color=color,marker='o',capsize=3)
        ax.axhline(0,color='#333',lw=1,ls='--');ax.grid(alpha=.2);ax.set(xlabel='Calibration blocks (%)',ylabel='BD-Rate vs tuned baseline (%)',xticks=[2,5,10,20],title='Random block sample' if split=='random' else 'Spatial calibration region')
        ax.legend(fontsize=8)
    fig.suptitle('Exact full-cloud NN; calibration blocks use baseline; remaining blocks use model × c\nFive prespecified seeds per split; error bars = standard deviation',fontsize=11)
    save(fig,'exact_mixed_bd_by_label_budget')
    quality=pd.read_csv(OUT/'exact_nn_by_case_rate.csv');q=quality[(quality.case!='reference')&quality.method.eq('per_rate')]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    groups=[g.delta_estimation_error_db.to_numpy() for _,g in q.groupby('rate')]
    ax.boxplot(groups,tick_labels=[f'R{i}' for i in range(5)],showfliers=True)
    ax.axhline(0,color='#333',lw=1,ls='--');ax.grid(axis='y',alpha=.2)
    ax.set(ylabel='Estimated ΔD1 − exact full-cloud ΔD1 (dB)',title='Block-local MSE aggregation error after per-rate calibration')
    save(fig,'block_estimator_vs_exact_nn')
    comparison=OUT/'codec_benchmark/comparison.csv'
    if comparison.exists():
        c=pd.read_csv(comparison);fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=np.arange(len(c))
        for ax,base,mixed,label in [(axes[0],'tuned_encode_sec','mixed_encode_sec','Encode time (s)'),(axes[1],'tuned_decode_sec','mixed_decode_sec','Decode time (s)')]:
            ax.bar(x-.18,c[base],width=.36,label='Tuned baseline',color='#1767ad');ax.bar(x+.18,c[mixed],width=.36,label='Online 10% calibration',color='#dc4f14')
            ax.set(xticks=x,xticklabels=[f'R{r}' for r in c.rate],ylabel=label);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Paired codec pilot — spatial seed 0, per-rate scalar; one run per rate/method',fontsize=11)
        save(fig,'paired_codec_times')
    print('Updated mixed-calibration plots')

if __name__=='__main__':main()
