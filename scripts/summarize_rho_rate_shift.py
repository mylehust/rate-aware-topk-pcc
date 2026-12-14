"""Descriptive rho-label distributions; external rows never enter fitting."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/topk_block_dataset_l16_refined_v2'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=pd.read_csv(ROOT/'results/topk_block_dataset_l16_v1/all_blocks.csv')
    train=train.assign(sequence=train.pc_name,rate=train.rate_idx,scope='training_full',rho=train.rho_label,n=train.num_points)
    thai=pd.read_csv(ROOT/'results/rho_l16_followup/thaidancer_oracle/Thaidancer_viewdep_vox12_blocks.csv')
    thai=thai.assign(sequence=thai.pc_name,rate=thai.rate_idx,scope='external_full_descriptive',rho=thai.rho_label,n=thai.num_points)
    replay=pd.read_csv(ROOT/'results/rho_block_replay_l16/block_comparison_wide.csv')
    replay=replay[replay.sample_group.eq('random') & ~replay.dataset.str.startswith('Thaidancer')]
    replay=replay.assign(sequence=replay.dataset,scope='external_random_pilot_descriptive',rho=replay.oracle_grid01_rho)
    data=pd.concat([x[['sequence','rate','scope','rho','n']] for x in [train,thai,replay]],ignore_index=True)
    records=[]
    for (scope,seq,rate),g in data.groupby(['scope','sequence','rate']):
        r=g.rho
        records.append(dict(scope=scope,sequence=seq,rate=int(rate),n_blocks=len(g),rho_min=r.min(),rho_q10=r.quantile(.1),rho_q25=r.quantile(.25),rho_median=r.median(),rho_q75=r.quantile(.75),rho_q90=r.quantile(.9),rho_max=r.max(),cap_percent=100*np.mean(abs(r-10)<=.500001/g.n),rho_le_1p2_percent=100*np.mean(r<=1.2)))
    summary=pd.DataFrame(records)
    summary.to_csv(OUT/'rho_distribution_by_sequence_rate.csv',index=False)
    summary.pivot(index=['scope','sequence'],columns='rate',values='rho_median').to_csv(OUT/'rho_median_matrix.csv')
    summary.pivot(index=['scope','sequence'],columns='rate',values='cap_percent').to_csv(OUT/'rho_cap_percent_matrix.csv')
    text=['# Phân bố nhãn rho theo sequence và rate','', 'Nhãn cũ: lưới 0,1; chỉ dùng mô tả. Dataset ngoài không tham gia huấn luyện/chọn cấu hình.','', 'Bảng ngoài StMichael/Bouquet chỉ gồm 16 block R0; CITIUSP/House gồm 8 block tại R0 và R4. Thaidancer có đủ 261 block × 5 rate. Không suy rộng pilot thành toàn bộ dataset.','', '| Sequence (phạm vi) | Rate | Block | rho trung vị | Q10–Q90 | Cap (%) |','|---|---:|---:|---:|---:|---:|']
    for r in records:text.append(f"| {r['sequence']} ({r['scope']}) | R{r['rate']} | {r['n_blocks']} | {r['rho_median']:.4f} | {r['rho_q10']:.3f}–{r['rho_q90']:.3f} | {r['cap_percent']:.2f} |")
    text += ['', 'Chênh lệch trong cùng một rate cho thấy prior theo rate thay đổi theo nội dung. Đây là bằng chứng về dịch chuyển phân bố nhãn, chưa chứng minh riêng rate_idx gây lỗi; cần ablation có/không rate_idx trên validation.']
    (OUT/'RATE_SHIFT.md').write_text('\n'.join(text)+'\n')
    print(summary[['scope','sequence','rate','n_blocks','rho_median','cap_percent']].to_string(index=False))

if __name__=='__main__':main()
