"""Plot fixed-payload oracle perturbation results and document their limits."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('results/rho_l16_oracle_sensitivity')


def main():
    rows=list(csv.DictReader((ROOT/'comparison.csv').open()))
    lookup={(r['rate'],r['method']):r for r in rows}
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for i,rate in enumerate(['3','4']):
        for j,metric in enumerate(['d1','d2']):
            ax=axes[i,j]
            key=metric+'_psnr_sym_minus_baseline_db'
            values=[float(lookup[(rate,method)][key]) for method in ['oracle','oracle_105','oracle_110']]
            ax.plot([1,1.05,1.10],values,'o-',color='#236ea3',label='Oracle rho multiplier; fixed payload')
            ax.axhline(0,color='#333333',ls='--',lw=1,label='Baseline')
            ax.axhline(float(lookup[(rate,'extratrees')][key]),color='#db8b24',ls=':',label='Actual ExtraTrees result')
            ax.axhline(float(lookup[(rate,'hgb')][key]),color='#b43e42',ls='-.',label='Actual HGB result')
            for x,y in zip([1,1.05,1.10],values):ax.annotate(f'{y:+.3f}',(x,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
            ax.set_xticks([1,1.05,1.10]);ax.set_xlim(.995,1.105)
            ax.set_title(f'Thaidancer R{rate}: {metric.upper()} symmetric PSNR')
            ax.set_xlabel('Multiplier applied to each block oracle rho')
            ax.set_ylabel('PSNR change vs baseline (dB)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,loc='lower left')
    fig.suptitle('Sensitivity to keeping extra points — latent 16\nOnly K changes in oracle variants; neural entropy payload is identical',fontsize=13)
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'oracle_sensitivity.{ext}',dpi=180)
    plt.close(fig)
    audit=json.loads(Path('results/rho_external_l16_hgb/payload_audit/repeatability.json').read_text())
    base_report=(ROOT/'RESULTS.md').read_text().split('\n\n## Interpretation')[0]
    with (ROOT/'RESULTS.md').open('w') as f:
        f.write(base_report)
        f.write('''

## Interpretation

Oracle D1 is within +0.0182 dB (R3) and +0.0042 dB (R4) of baseline, so these two results do not indicate an oracle-label/decoder mismatch. Uniform +5% rho loses 0.8215 dB (R3) and 1.1129 dB (R4) against baseline; +10% loses 1.5901/2.1163 dB. This isolates a causal quality loss from retaining extra candidates with a fixed neural payload.

The actual ML prediction varies by block; uniform perturbations do not reproduce those predictions exactly. HGB R3 keeps roughly 15.3% more total points than oracle, so the +10% trial does not fully reproduce its loss. Block-level optimal D1 is not guaranteed to optimize merged-cloud D1/D2 globally.

![Oracle sensitivity](oracle_sensitivity.png)

## House R4 audit

Repeated compression of blocks 262 and 582 without computing rho or K produced one main-payload variant per block in eight repeats: every repeat matched baseline and none matched the prior HGB payload. This does not establish the cause of the original discrepancy and does not prove direct K dependence. The codec calls neural compress before selecting K. Keep House R4 excluded until a valid run or a justified controlled comparison is available; do not bypass parity validation.

Even with identical neural payload, total bpp need not be exactly identical because K metadata and gzip size can change. Report measured bpp instead of claiming exact invariance.

## Next decision

The evidence supports investigating downward calibration/local quality checks for small rho, not an automatic penalty against underprediction. Use only original training sequences for calibration, and outer sequence validation of a calibration fitted on inner OOF predictions. The external sequences have already guided development and should not be presented as a fresh untouched test for the revised method. New thresholds/features should be selected using validation quality regret and runtime, not solely MAE rho.

[Original-sequence OOF diagnostic](oof_diagnostics/README.md) · [House audit JSON](../rho_external_l16_hgb/payload_audit/repeatability.json)
''')
        calibration_path=ROOT/'calibration_validation/summary.csv'
        if calibration_path.exists():
            calibration=list(csv.DictReader(calibration_path.open()))
            lookup={(r['method'],r['subset']):r for r in calibration}
            f.write('''

## Nested OOF calibration results (no external rows)

| Mapping | MAE, all labels | MAE, true rho <=1.2 |
|---|---:|---:|
''')
            for method in ['identity','isotonic_all','positive_loglinear_all',
                           'isotonic_predicted_rho_le2','positive_loglinear_predicted_rho_le2']:
                a=lookup[(method,'all')];b=lookup[(method,'true_rho_le1_2')]
                f.write(f"| {method} | {float(a['macro_mae']):.4f} | {float(b['macro_mae']):.4f} |\n")
            f.write('''
Calibrating all predictions reduces error among low true labels but worsens overall error. Restricting correction to predicted rho<=2 changes overall MAE only slightly. The true-rho<=1.2 subset is evaluation only and cannot be used as a deployment gate. None of these mappings has been selected or deployed based on Thaidancer; they have not been validated for PSNR regret. This experiment does not justify applying an arbitrary multiplier to all predictions.

[Calibration protocol and limitations](calibration_validation/README.md) · [Calibration metrics](calibration_validation/summary.csv)

## Soft-ratio diagnostic

soft_ratio=score_mean*candidate_ratio can be computed from existing training data without collecting new features. Its within-rate pooled Spearman coefficients are approximately 0.295, 0.328, 0.581, 0.755, 0.729 at R0–R4. This supports trying it as an input, not assuming it is a calibrated occupancy-count estimate. Counts above score thresholds still require raw candidate scores; no model using those counts has been trained here.

Steps not implemented in this diagnostic: a new soft/count-feature model, a rate-based search gate, and local PSNR refinement. Choose those on sequence validation with quality/runtime metrics before a new independent test. No claim that every baseline needs seven evaluations or that cap regions are always flat has been verified here.
''')
    assert all(v['distinct_main_payloads']==1 for v in audit['blocks'].values())
    print('Saved sensitivity figures and interpretation.')


if __name__=='__main__':main()
