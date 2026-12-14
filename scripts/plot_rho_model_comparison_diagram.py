"""Illustrate available model comparisons without claiming an overall winner."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_model_comparison_diagram'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
fig=plt.figure(figsize=(16,10),facecolor='white')
fig.text(.05,.95,'So sánh mô hình dự đoán ρ: từ validation đến codec',fontsize=23,weight='bold',color='#173653')
fig.text(.05,.91,'Bằng chứng hiện có trên 5 sequence gốc • Chưa bao gồm model bổ sung Thaidancer',fontsize=12,color='#526275')
flow=fig.add_axes([.04,.63,.92,.23]); flow.set_xlim(0,1);flow.set_ylim(0,1);flow.axis('off')
boxes=[(.01,'01  DỮ LIỆU','7 feature của block\nNhãn ρ từ dữ liệu quét'),
       (.265,'02  CÁC MÔ HÌNH','Ridge • ExtraTrees\nGradient Boosting (HGB)'),
       (.52,'03  VALIDATION','LOSO: train 4, giữ lại 1\nĐo MAE / RMSE của ρ'),
       (.775,'04  KIỂM TRA CODEC','Dự đoán ρ → chọn K điểm\nĐo RD + encode/decode time')]
for x,title,body in boxes:
    flow.add_patch(FancyBboxPatch((x,.16),.215,.71,boxstyle='round,pad=0.012,rounding_size=0.035',facecolor='#f0f5fa',edgecolor='#a8bfd3',linewidth=1.3))
    flow.text(x+.014,.71,title,weight='bold',fontsize=11,color='#173653')
    flow.text(x+.014,.43,body,fontsize=10.4,linespacing=1.8,color='#26394b',va='center')
for x in [.235,.49,.745]:
    flow.annotate('',xy=(x+.023,.51),xytext=(x-.005,.51),arrowprops=dict(arrowstyle='->',lw=1.7,color='#59758d'))

summary=list(csv.DictReader((ROOT/'results/rho_l16_final_summary/validation_summary.csv').open()))
value={r['model']:float(r['macro_mae']) for r in summary}
hgb=list(csv.DictReader((ROOT/'results/rho_l16_followup/nested_validation/validation_summary.csv').open()))
hgb_mae=next(float(r['macro_mae']) for r in hgb if r['config']=='M6_HGB_logq50_fixed05')
labels=['HGB hai tầng (q50)','ExtraTrees hai tầng','ExtraTrees một tầng','Ridge một tầng']
values=[hgb_mae,value['M6 ExtraTrees hai tầng'],value['M6 extratrees một tầng'],value['M6 ridge một tầng']]
ax=fig.add_axes([.19,.25,.34,.31])
ax.barh(labels,values,color=['#e6550d','#1764ab','#6e9fc9','#a9bdcf'],height=.57)
ax.invert_yaxis();ax.set_xlim(0,1.67);ax.set_xlabel('MAE ρ trung bình đều theo sequence — thấp hơn tốt hơn',fontsize=10)
ax.set_title('A. Độ chính xác dự đoán ρ (LOSO)',loc='left',weight='bold',fontsize=13,pad=18)
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
ax.set_axisbelow(True);ax.grid(axis='x',alpha=.18)
for i,v in enumerate(values):ax.text(v+.025,i,f'{v:.3f}',va='center',weight='bold')

panel=fig.add_axes([.59,.23,.36,.35]);panel.axis('off')
panel.add_patch(FancyBboxPatch((.01,.04),.96,.90,boxstyle='round,pad=0.015,rounding_size=.035',facecolor='#fff5ed',edgecolor='#f0c7a6'))
panel.text(.055,.81,'B. HGB khi đưa vào codec',weight='bold',fontsize=14,color='#923d13')
panel.text(.055,.66,'Ví dụ Thaidancer • D1 so với baseline',fontsize=11)
panel.text(.055,.49,'BD-Rate   +74,60%',fontsize=21,weight='bold',color='#b34121')
panel.text(.055,.32,'BD-PSNR  −1,563 dB',fontsize=21,weight='bold',color='#b34121')
panel.text(.055,.14,'MAE thấp nhất trong bảng A,\nnhưng vẫn mất chất lượng khi chạy codec.',fontsize=11,linespacing=1.6)
fig.text(.05,.12,'Kết luận: chọn mô hình theo chất lượng RD và chi phí thời gian, không chỉ MAE của ρ.',fontsize=15,weight='bold',color='#173653')
fig.text(.05,.065,'Giới hạn: HGB mới có 24/25 cấu hình codec hợp lệ; thời gian đối chứng là số lịch sử.\nModel hiện tại đã thêm dữ liệu Thaidancer: cần so lại cùng tập train/test trước khi kết luận “tốt nhất”.',fontsize=10.5,color='#526275',linespacing=1.7)
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'model_comparison_rationale.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
plt.close(fig)
print(OUT/'model_comparison_rationale.png')
