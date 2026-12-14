"""Review figures and decision summary for the g-curve pilot."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path('results/rho_g_curve_pilot_l16')


def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180)
    plt.close(fig)


def main():
    stats=pd.read_csv(ROOT/'curve_diagnostics.csv')
    sim=pd.read_csv(ROOT/'correction_simulation.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for rate in range(5):
        rows=stats[stats.rate_idx.eq(rate)]
        axes[0].scatter(np.full(len(rows),rate),rows.root_slope,s=15,alpha=.6)
        axes[1].scatter(np.full(len(rows),rate),rows.root_r2,s=15,alpha=.6)
    axes[0].set_yscale('log');axes[0].set_ylabel('Local dg / dlog(rho), log scale')
    axes[1].set_ylabel('Local linear fit R²');axes[1].set_ylim(-.02,1.02)
    for ax in axes:ax.set_xticks(range(5),[f'R{r}' for r in range(5)]);ax.grid(alpha=.2)
    fig.suptitle('Local g slopes vary across blocks, even when individual fits are good\nPilot: 8 blocks × 6 sequences × 5 rates; finite fits only')
    save(fig,'slope_variation_by_rate')

    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    selections=[]
    for seq in ['EPFL_vox13','boxer_viewdep_vox12','Thaidancer_viewdep_vox12']:
        row=stats[(stats.sequence.eq(seq))&stats.rate_idx.eq(4)].iloc[0]
        selections.append(row)
    for column,row in enumerate(selections):
        curve=pd.read_csv(ROOT/'curves'/f'{row.stem}.csv')
        local=curve[(curve.rho>=row.grid_oracle_rho*.7)&(curve.rho<=row.grid_oracle_rho*1.4)]
        g=local.g.to_numpy();finite=np.isfinite(g)
        ax=axes[0,column]
        ax.plot(local.rho[finite],g[finite],'o-',ms=3,label='Finite g values')
        ax.axhline(0,color='black',lw=.8)
        ax.set_xscale('log');ax.set_xlabel('rho');ax.set_ylabel('PSNR_AB − PSNR_BA (dB)')
        ax.set_title(f'{row.sequence}\nR4 block {row.block_id}; nonfinite g: {int((~finite).sum())}')
        ax.grid(alpha=.2)
        ax=axes[1,column]
        for metric,label in [('psnr_ab','PSNR_AB'),('psnr_ba','PSNR_BA'),('psnr_sym','Symmetric D1')]:
            valid=np.isfinite(local[metric])
            ax.plot(local.rho[valid],local.loc[valid,metric],'.-',ms=3,label=label)
        ax.set_xscale('log');ax.set_xlabel('rho');ax.set_ylabel('Finite PSNR (dB)');ax.grid(alpha=.2)
        ax.axvline(row.grid_oracle_rho,color='black',ls=':',label='Grid D1 optimum')
    axes[1,0].legend(fontsize=8)
    fig.suptitle('Examples near the grid D1 optimum — infinite/undefined values are omitted, not floored',fontsize=13)
    save(fig,'g_curve_examples')

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for i,steps in enumerate([1,2]):
        g=sim[sim.max_corrections.eq(steps)]
        axes[0].bar(i,100*g.accepted.mean(),color='#3179a6')
        axes[0].text(i,100*g.accepted.mean()+.3,f'{int(g.accepted.sum())}/{len(g)}',ha='center')
    means=sim.groupby('max_corrections').total_evals.mean()
    baseline=sim[sim.max_corrections.eq(1)].baseline_evals.mean()
    axes[1].bar([0,1,2],[baseline,means.loc[1],means.loc[2]],color=['#697782','#3179a6','#3179a6'])
    axes[0].set_xticks([0,1],['1 correction','2 corrections']);axes[0].set_ylabel('Converged without fallback (%)')
    axes[0].set_ylim(0,max(10,100*sim.accepted.mean()*2))
    axes[1].set_xticks([0,1,2],['Baseline','1 correction + fallback','2 corrections + fallback'],rotation=15)
    axes[1].set_ylabel('Mean distortion evaluations per block')
    fig.suptitle('Pilot: per-rate cross-sequence median slope, |g| ≤ 0.025 dB\nCounts are simulated metric calls, not measured codec wall time')
    save(fig,'correction_costs')

    lines=['# Quyết định sau bước 1: g(rho), latent 16','',
        '**Dữ liệu cũ không lưu đường quét đầy đủ.** Các cột label_psnr_ab/ba chỉ là tại nghiệm nhãn. Đã xuất mới 240 đường: 8 block cố định mỗi sequence × 6 sequence (5 nguồn và Thaidancer) × 5 rate. Đây là pilot, không phải toàn bộ 42.070 mẫu. Không train model mới hoặc chạy lại full codec.','',
        'Mỗi đường có PSNR_AB, PSNR_BA, D1 đối xứng, MSE_AB/BA, g có dấu và cờ perfect. Các điểm trùng K được gộp vì cùng một tập điểm. Có thêm lưới log-rho dày quanh nhãn. Giá trị vô hạn/không xác định được giữ nguyên, không ép thành số hữu hạn.','',
        '## Kết quả hình dạng và độ dốc','',
        '| Rate | Số đường | Có bracket hữu hạn cho g=0 | g hữu hạn đơn điệu trên toàn đường | Trung vị độ dốc cục bộ | Trung vị R² cục bộ |',
        '|---|---:|---:|---:|---:|---:|']
    for rate,g in stats.groupby('rate_idx'):
        lines.append(f'| R{rate} | {len(g)} | {100*g.finite_sign_bracket.mean():.1f}% | {100*g.finite_g_nondecreasing.mean():.1f}% | {g.root_slope.median():.3f} | {g.root_r2.median():.3f} |')
    lines += ['',f'{int((stats.finite_g_points<stats.curve_points).sum())}/240 đường có ít nhất một điểm g không hữu hạn. R² chỉ được tính ở cửa sổ có ít nhất ba điểm hữu hạn. R² cao của từng block không chứng minh các block dùng chung được một độ dốc. Ví dụ R4, độ dốc hữu hạn trải từ {stats[stats.rate_idx.eq(4)].root_slope.min():.2f} đến {stats[stats.rate_idx.eq(4)].root_slope.max():.2f}.','',
        '![Độ dốc](slope_variation_by_rate.png)','![Ví dụ](g_curve_examples.png)','',
        '## Mô phỏng sửa 1–2 bước','',
        'Độ dốc theo rate được học từ các sequence nguồn khác với sequence đang đánh giá. Thaidancer không tham gia ước lượng độ dốc. Mỗi bước đánh giá D1 thật tại K mới bằng candidate đã cache, không nội suy g để giả lập kết quả. Nếu không hội tụ thì quay về kết quả baseline.','',
        '| Phương án | Hội tụ không fallback | Số lần tính distortion trung bình |','|---|---:|---:|',
        f'| Baseline thật, đo bằng src/topk.py | — | {baseline:.3f} |']
    for steps,g in sim.groupby('max_corrections'):
        lines.append(f'| Dự đoán + tối đa {steps} bước sửa + fallback | {int(g.accepted.sum())}/{len(g)} ({100*g.accepted.mean():.2f}%) | {g.total_evals.mean():.3f} |')
    sensitive=sim[sim.rate_idx.ge(3)&sim.rho_start.le(2)&sim.max_corrections.eq(2)]
    lines += ['',f'Riêng nhóm R3–R4 với rho dự đoán <=2: {len(sensitive)} block–rate, {int(sensitive.accepted.sum())} hội tụ trong hai bước. Trung bình baseline {sensitive.baseline_evals.mean():.3f} lần, bản sửa + fallback {sensitive.total_evals.mean():.3f} lần.','',
        '![Chi phí](correction_costs.png)','',
        '**Chưa nên cài bản sửa dùng một độ dốc chung theo rate như mô phỏng này.** Tỷ lệ fallback cao làm tổng số lần tính tăng. Kết quả không phủ định mọi phương pháp cục bộ: secant/độ dốc riêng từng block hoặc tiêu chí chất lượng khác chưa được kiểm tra ở đây. Không suy từ số lần tính sang phần trăm encode-time khi chưa đo wall time.','',
        'Baseline ở đây dùng tham số hiện tại: rho ban đầu 1, threshold 0.025 dB, factor 2, cap 10; chưa phải baseline được tuning lại. Fallback mô phỏng khởi động search từ đầu, chưa tái sử dụng các lần đo. Pilot giữ cả cap/non-cap; không nên áp dụng kết luận trung bình cho riêng cap mà chưa phân tích nhóm.','',
        '## File để kiểm tra','',
        '- [Toàn bộ chẩn đoán từng đường](curve_diagnostics.csv)',
        '- [Độ dốc theo rate](summary_by_rate.csv)',
        '- [Mô phỏng từng block](correction_simulation.csv)',
        '- [Tổng hợp mô phỏng](simulation_summary.csv)',
        '- [Lựa chọn block và provenance](manifest.json)',
        '- curves/: các CSV PSNR hai chiều theo từng rho hiệu dụng (K/N).',
        '- [Protocol chi tiết](README.md)','',
        'Chưa thực hiện trong bước này: mở rộng bản đồ độ nhạy cho toàn bộ các sequence ngoài, cài guarded encoder, benchmark lặp nhiều lần hoặc sửa các bảng trong bản thảo chưa được cung cấp đường dẫn. HGB House R4 tiếp tục ghi là thiếu, không bỏ qua lỗi payload.']
    (ROOT/'DECISION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Saved plots and DECISION.md')


if __name__=='__main__':main()
