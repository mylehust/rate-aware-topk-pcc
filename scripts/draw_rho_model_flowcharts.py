"""Publication-ready vector flowcharts of the existing five-sequence model."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rho_flowchart_mpl')
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/rho_model_architecture'
INK='#18344C';BLUE='#EAF2FB';GREEN='#EAF5F0';ORANGE='#FFF3E5';GRAY='#F1F4F7'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})

def box(ax,x,y,w,h,text,fill=BLUE,edge='#ABC2D9',size=12,bold=False):
    patch=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.03,rounding_size=0.13',linewidth=1.25,edgecolor=edge,facecolor=fill,zorder=3)
    ax.add_patch(patch)
    ax.text(x,y,text,ha='center',va='center',fontsize=size,color=INK,fontweight='bold' if bold else 'normal',linespacing=1.25,zorder=4)

def arrow(ax,points,label=None,label_xy=None,dashed=False):
    # Orthogonal routing with separate straight pieces and a single final arrowhead.
    for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color='#60778B',lw=1.4,ls='--' if dashed else '-',zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,lw=1.4,color='#60778B',linestyle='--' if dashed else '-',zorder=2))
    if label:
        x,y=label_xy
        ax.text(x,y,label,ha='center',va='center',fontsize=10.5,color='#4B6377',bbox=dict(facecolor='white',edgecolor='none',pad=2),zorder=5)

def canvas(title,subtitle,height=13):
    fig,ax=plt.subplots(figsize=(14,height*.8))
    fig.patch.set_facecolor('white');ax.set(xlim=(0,16),ylim=(-.5,height));ax.axis('off')
    fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.025)
    fig.text(.5,.965,title,ha='center',va='top',fontsize=22,fontweight='bold',color=INK)
    fig.text(.5,.922,subtitle,ha='center',va='top',fontsize=11,color='#597084')
    return fig,ax

def save(fig,stem):
    for ext in ['svg','pdf','png']:fig.savefig(OUT/f'{stem}.{ext}',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

def training():
    fig,ax=canvas('Quy trình huấn luyện mô hình dự đoán ρ','ExtraTrees hai tầng • Codec latent 16 • Bộ dữ liệu năm sequence',13)
    box(ax,8,12,10.8,.85,'EPFL · Facade · Shiva · Boxer · Soldier\nMỗi sequence có năm mức rate R0–R4',size=12)
    box(ax,8,10.5,11.5,1.12,'CHUẨN BỊ MỖI MẪU BLOCK–RATE\nNeural encoder → giải mã nội bộ → candidate và score\nQuét ρ = 0,1…10, bước 0,1; chọn D1 đối xứng cao nhất làm nhãn',size=11.5)
    box(ax,8,8.85,11.5,1.3,'BẢNG DỮ LIỆU: 42.070 MẪU\nX = [num_points, rate_idx, score_q50, score_entropy,\nscore_max, score_std, candidate_ratio]       y = rho_label\nKiểm tra dữ liệu hợp lệ và trùng lặp; không chuẩn hóa feature',size=11)
    box(ax,7.4,7.15,8.1,.95,'CHIA THEO SEQUENCE — LOSO, LẶP 5 LƯỢT\n4 sequence train; giữ toàn bộ rate của sequence còn lại',fill=GRAY,size=11.4)
    box(ax,14.0,7.15,3,.95,'VALIDATION\n1 sequence giữ lại',fill=GRAY,size=10.5)
    box(ax,4.1,5.55,5.9,1.05,'DỮ LIỆU CHO CLASSIFIER\nToàn bộ mẫu trong fold train\nNhãn cap = 1 nếu ρ_label ≈ 10; còn lại = 0',fill=GREEN,edge='#A5CCB8',size=10.8)
    box(ax,11.5,5.55,5.9,1.05,'DỮ LIỆU CHO REGRESSOR\nChỉ mẫu non-cap trong fold train\nMục tiêu hồi quy: log(ρ_label)',fill=ORANGE,edge='#DDC09B',size=11)
    box(ax,4.1,3.95,5.9,1.05,'EXTRATREES CLASSIFIER\n300 cây quyết định\nHọc xác suất chạm trần ρ = 10',fill=GREEN,edge='#A5CCB8',size=12,bold=True)
    box(ax,11.5,3.95,5.9,1.05,'EXTRATREES REGRESSOR\n300 cây quyết định\nHọc dự đoán log(ρ) trên non-cap',fill=ORANGE,edge='#DDC09B',size=12,bold=True)
    box(ax,8,2.18,11,1.05,'ĐÁNH GIÁ TRÊN SEQUENCE GIỮ LẠI\nClassifier → chọn nhánh cap / regressor → dự đoán ρ\nMAE ρ và precision/recall cap, báo cáo theo sequence và rate',fill=GRAY,size=11.3)
    box(ax,8,.45,11,1.05,'MODEL CUỐI ĐỂ ĐƯA VÀO CODEC\nCố định cấu hình → train lại hai tầng trên cả năm sequence\nLưu classifier + regressor + feature + ngưỡng 0,5 trong file .joblib',fill=BLUE,edge='#688EBA',size=11.5,bold=True)
    for a,b in [(11.57,11.08),(9.94,9.50),(8.20,7.63)]:arrow(ax,[(8,a),(8,b)])
    arrow(ax,[(11.45,7.15),(12.5,7.15)])
    for x in [4.1,11.5]:
        arrow(ax,[(7.4,6.67),(7.4,6.35),(x,6.35),(x,6.075)])
        arrow(ax,[(x,5.025),(x,4.475)])
        arrow(ax,[(x,3.425),(x,3.05),(8,3.05),(8,2.705)])
    arrow(ax,[(14,6.675),(15.25,6.675),(15.25,2.18),(13.5,2.18)],dashed=True)
    arrow(ax,[(8,1.655),(8,.975)])
    save(fig,'training_flowchart')

def inference():
    fig,ax=canvas('Cấu trúc mô hình và luồng dự đoán trong encoder','Bản direct ρ đang dùng • Không chạy search hoặc kiểm tra distortion',12)
    box(ax,8,11,11,1,'BLOCK ĐẦU VÀO: N ĐIỂM, RATE HIỆN TẠI\nNeural encoder → giải mã nội bộ → M candidate và score',size=12)
    box(ax,8,9.45,11,1,'VECTOR 7 FEATURE\n[num_points, rate_idx, score_q50, score_entropy,\nscore_max, score_std, candidate_ratio]',size=11.8)
    box(ax,8,7.9,9,.95,'EXTRATREES CLASSIFIER — 300 CÂY\nĐầu ra: xác suất chạm trần p_cap',fill=GREEN,edge='#A5CCB8',size=12,bold=True)
    diamond=Polygon([(8,7.0),(10.1,6.12),(8,5.24),(5.9,6.12)],closed=True,facecolor='#FFF8DF',edgecolor='#C7AD55',lw=1.4,zorder=3)
    ax.add_patch(diamond);ax.text(8,6.12,'p_cap ≥ 0,5?',ha='center',va='center',fontsize=14,color=INK,fontweight='bold')
    box(ax,3.5,4.45,4.5,1.0,'NHÁNH CHẠM TRẦN\nρ = 10',fill=GREEN,edge='#A5CCB8',size=13,bold=True)
    box(ax,11.8,4.45,6.1,1.0,'EXTRATREES REGRESSOR — 300 CÂY\nNhận cùng 7 feature, dự đoán ŷ = log(ρ)',fill=ORANGE,edge='#DDC09B',size=11.5,bold=True)
    box(ax,11.8,2.95,6.1,.8,'Đổi về hệ số: ρ = exp(ŷ)',fill=ORANGE,edge='#DDC09B',size=12)
    box(ax,8,1.45,11,.95,'CHỌN SỐ ĐIỂM GIỮ LẠI\nGiới hạn ρ trong [1/N, 10] → K = clip(round(N × ρ), 1, M)',size=12,bold=True)
    box(ax,8,-.05,11,.8,'Giữ K candidate có score cao nhất · Ghi K vào bitstream',fill=GRAY,size=12)
    arrow(ax,[(8,10.5),(8,9.95)]);arrow(ax,[(8,8.95),(8,8.375)]);arrow(ax,[(8,7.425),(8,7)])
    arrow(ax,[(5.9,6.12),(3.5,6.12),(3.5,4.95)],label='Có',label_xy=(4.4,6.12))
    arrow(ax,[(10.1,6.12),(11.8,6.12),(11.8,4.95)],label='Không',label_xy=(11.15,6.12))
    arrow(ax,[(11.8,3.95),(11.8,3.35)])
    arrow(ax,[(3.5,3.95),(3.5,2.2),(8,2.2),(8,1.925)])
    arrow(ax,[(11.8,2.55),(11.8,2.2),(8,2.2),(8,1.925)])
    arrow(ax,[(8,.975),(8,.35)])
    save(fig,'model_inference_flowchart')

def main():
    OUT.mkdir(parents=True,exist_ok=True);training();inference()
    (OUT/'README.md').write_text('# Lưu đồ model rho đang dùng\n\nHai hình mô tả bản ExtraTrees hai tầng, latent 16, năm sequence cũ. SVG có thể chỉnh sửa và phóng to; PDF dùng cho báo cáo; PNG để xem nhanh.\n\n- [Quy trình train](training_flowchart.pdf)\n- [Kiến trúc và dự đoán trong encoder](model_inference_flowchart.pdf)\n\nLOSO là validation theo sequence; model cuối được train lại trên cả năm sequence. Hai tầng được fit riêng. Bộ này chưa có nhãn mịn hoặc cohort sáu sequence. Chi tiết tham số ở scripts/train_rho_l16_final.py và src/rho_direct.py. Luồng chính minh họa đầu vào hợp lệ; các nhánh xử lý lỗi/đầu vào rỗng trong code không vẽ.\n')
    print(OUT)

if __name__=='__main__':main()
