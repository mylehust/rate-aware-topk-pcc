"""Plot full-cloud oracle perturbation versus frozen-model relative errors."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rho_thaidancer_rd_mpl')
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_thaidancer_rd_diagnosis_l16'

def main():
    t=pd.read_csv(OUT/'oracle_and_relative_error_all_rates.csv').sort_values('rate')
    assert len(t)==5
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    ax=axes[0]
    ax.plot(t.rate,t.median_signed_relative_error_percent,'o-',label='Relative to grid oracle',color='#1767ad')
    ax.plot(t.rate,t.median_relative_error_vs_baseline_percent,'s--',label='Relative to baseline K/N',color='#666')
    ax.set(ylabel='Median signed rho error (%)',ylim=(0,8),title='Relative prediction bias stays around 5–7%')
    ax.legend(fontsize=8)
    ax=axes[1]
    bars=ax.bar(t.rate,-t.oracle105_delta_vs_oracle_db,color='#dc4f14',width=.6)
    for bar,value in zip(bars,-t.oracle105_delta_vs_oracle_db):
        ax.text(bar.get_x()+bar.get_width()/2,value+.025,f'{value:.3f}',ha='center',fontsize=9)
    ax.set(ylabel='D1 loss from oracle to oracle ×1.05 (dB)',ylim=(0,1.3),title='A fixed +5% rho perturbation costs more at high rates')
    for ax in axes:
        ax.set(xticks=range(5),xticklabels=[f'R{i}' for i in range(5)],xlabel='Rate');ax.grid(axis='y',alpha=.25)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'relative_bias_and_oracle_sensitivity.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
