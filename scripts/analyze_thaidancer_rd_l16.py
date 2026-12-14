"""Diagnose measured direct-rho D1 RD loss; no codec rerun or model fitting."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rho_thaidancer_rd_mpl')
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compute_bd_d1 import bj_delta

SOURCE=ROOT/'results/rho_external_l16/comparison.csv'
OUT=ROOT/'results/rho_thaidancer_rd_diagnosis_l16'
THAI='Thaidancer_viewdep_vox12'
NAMES={'RWT70 – StMichael':'StMichael','RWT130 – Bouquet':'Bouquet',THAI:'Thaidancer','CITIUSP_vox13':'CITIUSP','House_without_roof_00057_vox12':'House'}

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(SOURCE).sort_values(['dataset','rate'])
    assert len(data)==25 and not data.duplicated(['dataset','rate']).any()
    measured=data[['dataset','rate','baseline_bpp','model_bpp','baseline_d1_psnr_sym','model_d1_psnr_sym']].copy()
    measured['delta_psnr_same_rate_db']=measured.model_d1_psnr_sym-measured.baseline_d1_psnr_sym
    measured['bpp_change_percent']=100*(measured.model_bpp/measured.baseline_bpp-1)
    slopes=[]
    for seq,g in measured.groupby('dataset'):
        assert g.rate.tolist()==list(range(5))
        b=g.baseline_bpp.to_numpy();p=g.baseline_d1_psnr_sym.to_numpy()
        assert np.all(np.diff(b)>0) and np.all(np.diff(p)>0)
        basecurve=PchipInterpolator(np.log(b),p,extrapolate=False)
        measured.loc[g.index,'delta_psnr_same_model_bpp_db']=g.model_d1_psnr_sym.to_numpy()-basecurve(np.log(g.model_bpp.to_numpy()))
        for i in range(4):
            slopes.append(dict(dataset=seq,segment=f'R{i}–R{i+1}',rate_from=i,rate_to=i+1,
                bpp_from=b[i],bpp_to=b[i+1],psnr_from=p[i],psnr_to=p[i+1],
                delta_bpp=b[i+1]-b[i],delta_psnr_db=p[i+1]-p[i],
                slope_db_per_bpp=(p[i+1]-p[i])/(b[i+1]-b[i]),
                slope_db_per_bitrate_doubling=(p[i+1]-p[i])/np.log2(b[i+1]/b[i])))
    measured.to_csv(OUT/'delta_psnr_by_dataset_rate.csv',index=False)
    slopes=pd.DataFrame(slopes);slopes.to_csv(OUT/'baseline_slopes_by_segment.csv',index=False)
    slopes.pivot(index='dataset',columns='segment',values='slope_db_per_bitrate_doubling').to_csv(OUT/'baseline_slope_comparison_db_per_doubling.csv')
    t=measured[measured.dataset.eq(THAI)].copy()
    t.to_csv(OUT/'thaidancer_delta_psnr_by_rate.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    ax=axes[0]
    for prefix,label,color,style in [('baseline','Baseline search','#1767ad','-'),('model','Direct rho ExtraTrees','#dc4f14','--')]:
        b=t[prefix+'_bpp'].to_numpy();p=t[prefix+'_d1_psnr_sym'].to_numpy()
        xx=np.linspace(np.log(b.min()),np.log(b.max()),400)
        ax.plot(np.exp(xx),PchipInterpolator(np.log(b),p)(xx),style,color=color,label=label)
        ax.scatter(b,p,color=color,marker='o' if prefix=='baseline' else 's',s=28,zorder=3)
    for r in t.itertuples():
        ax.annotate('',xy=(r.model_bpp,r.model_d1_psnr_sym),xytext=(r.baseline_bpp,r.baseline_d1_psnr_sym),arrowprops=dict(arrowstyle='<->',color='#555',lw=.8))
        ax.annotate(f'R{r.rate}',(r.baseline_bpp,r.baseline_d1_psnr_sym),xytext=(4,6),textcoords='offset points',fontsize=9)
    ax.set(xlabel='Bitrate (bpp)',ylabel='D1 symmetric PSNR (dB)',title='Thaidancer: measured RD curves');ax.legend(fontsize=9);ax.grid(alpha=.25)
    ax=axes[1]
    bars=ax.bar(t.rate,t.delta_psnr_same_rate_db,color='#dc4f14',width=.6)
    for bar,val in zip(bars,t.delta_psnr_same_rate_db):ax.text(bar.get_x()+bar.get_width()/2,val-.035,f'{val:+.3f}',ha='center',va='top',fontsize=10)
    ax.set(xticks=range(5),xticklabels=[f'R{i}' for i in range(5)],ylabel='Model − baseline D1 (dB)',title='PSNR gap at each measured rate',ylim=(-1.22,.03));ax.axhline(0,color='#333',lw=.8);ax.grid(axis='y',alpha=.25)
    save(fig,'thaidancer_rd_and_psnr_gap')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for seq,g in slopes.groupby('dataset'):
        for ax,col in zip(axes,['slope_db_per_bpp','slope_db_per_bitrate_doubling']):
            ax.plot(g.rate_from,g[col],marker='o',label=NAMES[seq],lw=2.8 if seq==THAI else 1.4,alpha=1 if seq==THAI else .75)
    for ax in axes:ax.set(xticks=range(4),xticklabels=[f'R{i}–R{i+1}' for i in range(4)],xlabel='Baseline RD segment');ax.grid(alpha=.25)
    axes[0].set(ylabel='ΔPSNR / Δbpp (dB/bpp)',title='Absolute-bitrate secant slopes')
    axes[1].set(ylabel='ΔPSNR / Δlog₂(bpp) (dB/doubling)',title='Slopes normalized for bitrate scale')
    axes[1].legend(fontsize=8);save(fig,'baseline_slope_comparison')
    # Diagnostic idealized replacement, not measured codec results. All variants
    # integrated over a COMMON quality interval to avoid changing-overlap bias.
    b=t.baseline_bpp.to_numpy();p=t.baseline_d1_psnr_sym.to_numpy();m=t.model_bpp.to_numpy();q=t.model_d1_psnr_sym.to_numpy()
    variants={'measured':q,'ideal_fix_R3_R4':np.where(t.rate.ge(3),p,q),'ideal_fix_R2_R3_R4':np.where(t.rate.ge(2),p,q),'ideal_fix_R0_R1_R2':np.where(t.rate.le(2),p,q)}
    lo=max(p.min(),*(v.min() for v in variants.values()));hi=min(p.max(),*(v.max() for v in variants.values()))
    rows=[]
    for name,values in variants.items():
        basecurve=PchipInterpolator(p,np.log(b));curve=PchipInterpolator(values,np.log(m))
        common_bd=100*np.expm1((curve.integrate(lo,hi)-basecurve.integrate(lo,hi))/(hi-lo))
        rows.append(dict(variant=name,bd_rate_own_overlap_percent=bj_delta(b,p,m,values,mode=1),bd_psnr_db=bj_delta(b,p,m,values,mode=0),bd_rate_common_quality_interval_percent=float(common_bd),common_psnr_low=lo,common_psnr_high=hi))
    counter=pd.DataFrame(rows);counter.to_csv(OUT/'idealized_rate_repair_diagnostic.csv',index=False)
    old=pd.read_csv(ROOT/'results/rho_external_l16/bd_comparison.csv').set_index('dataset')
    np.testing.assert_allclose(rows[0]['bd_rate_own_overlap_percent'],old.loc[THAI,'d1_bd_rate_percent'],atol=1e-5)
    np.testing.assert_allclose(rows[0]['bd_psnr_db'],old.loc[THAI,'d1_bd_psnr_db'],atol=1e-5)
    # Same-bpp endpoint outside baseline support is intentionally NaN, no extrapolation.
    finite=t.delta_psnr_same_model_bpp_db.notna()
    max_gap_change=float(np.max(abs(t.loc[finite,'delta_psnr_same_model_bpp_db']-t.loc[finite,'delta_psnr_same_rate_db'])))
    lines=['# Chẩn đoán đường RD Thaidancer — latent 16','',
        'Dùng kết quả codec đã có của ExtraTrees direct rho so với baseline search. Không train hoặc chạy lại codec. Đường nối dùng PCHIP của PSNR theo log(bpp), trong miền đã đo.', '',
        '## 1. PSNR tại từng rate','',
        '| Rate | Bpp baseline | Bpp model | D1 baseline | D1 model | ΔD1 model−baseline (dB) |','|---|---:|---:|---:|---:|---:|']
    for r in t.itertuples():lines.append(f'| R{r.rate} | {r.baseline_bpp:.6f} | {r.model_bpp:.6f} | {r.baseline_d1_psnr_sym:.4f} | {r.model_d1_psnr_sym:.4f} | {r.delta_psnr_same_rate_db:+.4f} |')
    lines+=['','![RD và chênh lệch PSNR](thaidancer_rd_and_psnr_gap.png)','',
        f'Bpp model/baseline ở cùng rate không hoàn toàn bằng nhau. CSV có thêm chênh PSNR tại đúng bpp model bằng nội suy baseline, không ngoại suy; độ khác với chênh cùng rate tối đa {max_gap_change:.6f} dB ở các điểm có miền hỗ trợ. R4 model hơi vượt bpp lớn nhất baseline nên không nội suy điểm này.', '',
        'Mất PSNR xuất hiện ở cả năm rate, tăng mạnh từ R2. R3–R4 nặng nhất; không phải lỗi chỉ có ở hai rate cuối.', '',
        '## 2. Độ dốc baseline','',
        'Độ dốc là secant giữa hai điểm đo, không phải đạo hàm cục bộ. dB/bpp phụ thuộc thang bitrate; so thêm dB trên một lần nhân đôi bpp = ΔPSNR/Δlog₂(bpp). Các đoạn là các rate tương ứng, không nhất thiết cùng PSNR giữa các sequence.', '',
        '| Sequence | R0–R1 | R1–R2 | R2–R3 | R3–R4 |','|---|---:|---:|---:|---:|']
    for seq,g in slopes.groupby('dataset'):lines.append('| '+NAMES[seq]+' | '+' | '.join(f'{v:.3f}' for v in g.slope_db_per_bitrate_doubling)+' |')
    lines+=['','Đơn vị bảng: dB mỗi lần nhân đôi bpp.','', 'Thaidancer không có đường baseline thoải nhất khi chuẩn hóa theo log-bitrate: R3–R4 đạt 1,642 dB/nhân đôi, so với Bouquet 1,230; House 1,526; StMichael 1,580; CITIUSP 1,934. Vì vậy không thể quy BD-Rate cao riêng cho đường baseline thoải hơn mọi sequence. Khác biệt chính còn nằm ở mức mất PSNR model lớn và kéo dài qua nhiều rate.','', '![Độ dốc baseline](baseline_slope_comparison.png)', '',
        '## 3. Kịch bản sửa lý tưởng — chỉ là mô phỏng','',
        'Thay PSNR model tại các rate được chọn bằng PSNR baseline cùng rate, giữ bpp model. Đây không phải kết quả của thuật toán sửa và không có đảm bảo khả thi/chi phí. So BD-Rate trên cùng khoảng PSNR giữa mọi kịch bản để tránh thay miền tích phân.', '',
        '| Kịch bản | BD-Rate trên miền PSNR chung (%) |','|---|---:|']
    for r in rows:lines.append(f"| {r['variant']} | {r['bd_rate_common_quality_interval_percent']:+.3f} |")
    lines+=['',f'Miền PSNR chung: {lo:.6f}–{hi:.6f} dB. CSV đồng thời ghi BD tính trên miền chồng lấn riêng từng cặp; không trộn hai cách khi so kết quả.', '',
        'Sửa R3–R4 có thể giảm thiệt hại nhưng không khôi phục toàn bộ đường RD vì R0–R2 cũng mất PSNR. Không cộng/chuẩn hóa mức mất dB theo rate để suy thành đóng góp BD-Rate: phép nội suy và miền chồng lấn có ảnh hưởng.', '',
        'Đồ thị này giải thích độ nhạy của chỉ số BD, không tự chứng minh nguyên nhân dự đoán rho sai. Các kiểm chứng oracle/K nằm trong rho_l16_oracle_sensitivity và rho_block_replay_l16.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (OUT/'provenance.json').write_text(json.dumps(dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),codec='latent16',model='original five-sequence ExtraTrees direct rho',measured_rows=25,no_codec_rerun=True,verification='Original Thaidancer BD-Rate/BD-PSNR reproduced within 1e-5'),indent=2)+'\n')
    print(t[['rate','delta_psnr_same_rate_db']].to_string(index=False));print(slopes.pivot(index='dataset',columns='segment',values='slope_db_per_bitrate_doubling').to_string());print(counter.to_string(index=False))

if __name__=='__main__':main()
