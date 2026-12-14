"""Two-curve RD plots and actual paired GPU codec time summaries."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compute_bd_d1 import bj_delta

OUT=ROOT/'results/rho_partial_codec_benchmark_l16'
NAMES=['RWT70 – StMichael','RWT130 – Bouquet','Thaidancer_viewdep_vox12','House_without_roof_00057_vox12','CITIUSP_vox13']
SHORT=['StMichael','Bouquet','Thaidancer','House','CITIUSP']
STYLE=[('baseline','Baseline','#1764ab','-','o'),('model','New model','#e6550d','--','^')]


def export(fig,name):
    for suffix in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{suffix}',dpi=190,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def rd_plot(points,name,title,note,metric="D1"):
    column=metric.lower()+"_psnr_sym"
    fig,axes=plt.subplots(3,2,figsize=(13.5,12))
    fig.subplots_adjust(hspace=.4,wspace=.25,top=.92,bottom=.1)
    bd=[]
    for seq,short,ax in zip(NAMES,SHORT,axes.flat):
        curves={}
        for method,label,color,line,marker in STYLE:
            g=points[points.dataset.eq(seq)&points.method.eq(method)].dropna(subset=[column]).sort_values('rate')
            x,y=g.bpp.to_numpy(float),g[column].to_numpy(float)
            if len(g)>1:
                grid=np.geomspace(x.min(),x.max(),300)
                ax.plot(grid,PchipInterpolator(np.log(x),y)(np.log(grid)),color=color,linestyle=line,linewidth=1.9)
            ax.plot(x,y,linestyle='none',marker=marker,color=color,markersize=5.5,
                    markerfacecolor='white' if method=='baseline' else color,label=label)
            curves[method]=g
        ax.set_title(short,loc='left',fontweight='bold')
        ax.set_xlabel('Bitrate (bpp)')
        ax.set_ylabel(f'{metric} symmetric PSNR (dB)')
        ax.grid(alpha=.25)
        a,b=curves['baseline'],curves['model']
        if len(a)==len(b)==5:
            row=dict(dataset=seq,bd_rate_percent=bj_delta(a.bpp,a[column],b.bpp,b[column],mode=1),
                bd_psnr_db=bj_delta(a.bpp,a[column],b.bpp,b[column],mode=0))
            bd.append(row)
            ax.text(.97,.04,f"BD-Rate: {row['bd_rate_percent']:+.2f}%\nBD-PSNR: {row['bd_psnr_db']:+.3f} dB",
                transform=ax.transAxes,ha='right',fontsize=8.5,bbox=dict(facecolor='white',edgecolor='#ddd',alpha=.95))
            for rate in range(5):
                aa=a[a.rate.eq(rate)].iloc[0]
                bb=b[b.rate.eq(rate)].iloc[0]
                ax.annotate(f'R{rate}',(aa.bpp,min(aa[column],bb[column])),xytext=(0,-12),textcoords='offset points',ha='center',fontsize=8,color='#555')
        else:
            ax.text(.97,.04,('D2 unavailable' if metric=='D2' and len(a)==len(b)==0 else f'Pending: {min(len(a),len(b))}/5 rates'),transform=ax.transAxes,ha='right',fontsize=9)
        ax.margins(x=.06,y=.15)
    axes.flat[-1].axis('off')
    handles=[Line2D([0],[0],color=color,linestyle=line,marker=marker,
        markerfacecolor='white' if method=='baseline' else color,linewidth=1.9,label=label)
        for method,label,color,line,marker in STYLE]
    axes.flat[-1].legend(handles=handles,loc='upper left',frameon=False,fontsize=11)
    fig.suptitle(title,fontsize=15)
    export(fig,name)
    return bd


def delta_plot(points,name,title):
    fig,axes=plt.subplots(3,2,figsize=(12,9))
    fig.subplots_adjust(hspace=.45,wspace=.25,top=.90,bottom=.1)
    for seq,short,ax in zip(NAMES,SHORT,axes.flat):
        a=points[points.dataset.eq(seq)&points.method.eq('baseline')].set_index('rate')
        b=points[points.dataset.eq(seq)&points.method.eq('model')].set_index('rate')
        rates=sorted(set(a.index)&set(b.index))
        ax.axhline(0,color='#1764ab',linestyle='--',linewidth=1)
        ax.plot(rates,[b.loc[r,'d1_psnr_sym']-a.loc[r,'d1_psnr_sym'] for r in rates],color='#e6550d',marker='^')
        ax.set_xticks(range(5),[f'R{i}' for i in range(5)])
        ax.set_title(short,loc='left',fontweight='bold')
        ax.set_ylabel('Model − baseline D1 (dB)')
        ax.grid(alpha=.25)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.05,.8,'Difference at corresponding rate points.\nThe two methods have near-equal bpp.\nZero means equal D1 PSNR.',transform=axes.flat[-1].transAxes,va='top',fontsize=11,linespacing=1.6)
    fig.suptitle(title,fontsize=14)
    export(fig,name)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=json.loads((OUT/'protocol.json').read_text())
    repetitions=protocol['repetitions']
    planned=repetitions*len(NAMES)*5
    reference=pd.read_csv(ROOT/'results/rho_partial_all_sequences_l16/metrics.csv')
    reference=reference[reference.method.isin(['baseline','partial_train_model'])].copy()
    reference['method']=reference.method.replace({'partial_train_model':'model'})
    rd_plot(reference,'reference_rd_d1','Baseline vs new model — completed candidate replay',
        'Reference replay, not the fresh timing benchmark. Matched backend within each sequence.\nThaidancer full cloud includes training blocks; other sequences used no labels for training.')
    delta_plot(reference,'reference_delta_d1','Completed replay — D1 difference at measured R0–R4')
    columns=['repeat','dataset','rate','method','bpp','d1_psnr_sym']
    quality=pd.read_csv(OUT/'quality.csv') if (OUT/'quality.csv').exists() else pd.DataFrame(columns=columns)
    primary=quality[quality.repeat.eq(0)]
    actual_bd=rd_plot(primary,'actual_codec_rd_d1','Baseline vs new model — actual newly decoded GPU codec outputs (repeat 0)',
        'Points use actual newly encoded bitstreams and decoded PLY files; lines: PCHIP in ln(bpp).\nThaidancer contains training blocks. Empty panels are pending, not inferred from replay.')
    pd.DataFrame(actual_bd,columns=['dataset','bd_rate_percent','bd_psnr_db']).to_csv(OUT/'actual_bd_d1.csv',index=False)
    actual_d2=rd_plot(primary,'actual_codec_rd_d2','Baseline vs new model — D2','',metric='D2')
    pd.DataFrame(actual_d2,columns=['dataset','bd_rate_percent','bd_psnr_db']).to_csv(OUT/'actual_bd_d2.csv',index=False)
    if len(primary):
        delta_plot(primary,'actual_delta_d1','Actual GPU codec — D1 difference at measured R0–R4 (repeat 0)')
    path=OUT/'runs.csv'
    runs=pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['repeat','dataset','rate'])
    by_rate=[]
    for (seq,rate),g in runs.groupby(['dataset','rate']):
        row=dict(dataset=seq,rate=int(rate),repetitions=len(g))
        for method in ['baseline','model']:
            for measure in ['encode','decode']:
                s=g[method+'_'+measure+'_sec']
                row[method+'_'+measure+'_sec_mean']=s.mean()
                row[method+'_'+measure+'_sec_std']=s.std(ddof=1)
        by_rate.append(row)
    times=pd.DataFrame(by_rate)
    times.to_csv(OUT/'time_by_rate.csv',index=False)
    if len(times):
        for measure in ['encode','decode']:
            fig,axes=plt.subplots(3,2,figsize=(12,10))
            fig.subplots_adjust(hspace=.4,wspace=.28,top=.91,bottom=.08)
            for seq,short,ax in zip(NAMES,SHORT,axes.flat):
                g=times[times.dataset.eq(seq)].sort_values('rate')
                for method,label,color,line,marker in STYLE:
                    ax.errorbar(g.rate,g[method+'_'+measure+'_sec_mean'],yerr=g[method+'_'+measure+'_sec_std'].fillna(0),color=color,marker=marker,linestyle=line,capsize=3,label=label)
                ax.set_xticks(range(5),[f'R{i}' for i in range(5)])
                ax.set_title(short,loc='left',fontweight='bold')
                ax.set_ylabel(measure.capitalize()+' time (seconds)')
                ax.grid(alpha=.25)
            axes.flat[-1].axis('off')
            axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),frameon=False,loc='upper left')
            fig.suptitle(f'Fresh paired GPU codec — {measure} time, mean ± sample std',fontsize=14)
            fig.text(.5,.02,'Only completed pairs. Repetition counts are in time_by_rate.csv; one repetition has no estimated std.',ha='center',fontsize=9)
            export(fig,'actual_'+measure+'_time')
    totals=[]
    by_repeat=[]
    for seq,g in runs.groupby('dataset'):
        complete=[group for _,group in g.groupby('repeat') if len(group)==5 and set(group.rate)==set(range(5))]
        if not complete:
            continue
        for group in complete:
            rep=int(group.repeat.iloc[0])
            row=dict(dataset=seq,run=rep+1,repeat=rep)
            for measure in ['encode','decode']:
                for method in ['baseline','model']:
                    row[f'{method}_{measure}_total_sec']=group[f'{method}_{measure}_sec'].sum()
                row[f'{measure}_delta_percent']=100*(row[f'model_{measure}_total_sec']/row[f'baseline_{measure}_total_sec']-1)
            by_repeat.append(row)
        a=np.array([part.baseline_encode_sec.sum() for part in complete])
        b=np.array([part.model_encode_sec.sum() for part in complete])
        c=np.array([part.baseline_decode_sec.sum() for part in complete])
        d=np.array([part.model_decode_sec.sum() for part in complete])
        totals.append(dict(dataset=seq,complete_repetitions=len(complete),baseline_encode_total_mean=a.mean(),model_encode_total_mean=b.mean(),
            encode_delta_percent=100*(b.mean()/a.mean()-1),encode_delta_std_percent=np.std(100*(b/a-1),ddof=1) if len(a)>1 else np.nan,
            baseline_decode_total_mean=c.mean(),model_decode_total_mean=d.mean(),decode_delta_percent=100*(d.mean()/c.mean()-1)))
    pd.DataFrame(totals).to_csv(OUT/'time_by_sequence.csv',index=False)
    pd.DataFrame(by_repeat).to_csv(OUT/'time_by_sequence_and_repeat.csv',index=False)
    lines=['# Benchmark thời gian GPU — baseline và model thêm 10% Thaidancer','',
        f'Đã đo {len(runs)}/{planned} cặp chạy (mỗi cặp gồm encode + decode của cả baseline và model). Mục tiêu: {repetitions} lần × 25 cấu hình.',
        'Baseline: fast search D1, threshold 0,025; factor 2; rho đầu 1; cap 10. Model: ExtraTrees cố định seed 0, không search.',
        'Thời gian lấy từ time_stats.log của các lượt chạy mới, không dùng số lịch sử. Thứ tự hai phương án được luân phiên.',
        'Đường RD actual dùng repetition 0, từ bitstream và PLY mới. Các lần lặp khác vẫn được lưu trong quality.csv.', '',
        '| Sequence | Số lần đủ 5 rate | Δ encode (%) | Δ decode (%) | BD-Rate D1 actual (%) | BD-PSNR D1 actual (dB) |',
        '|---|---:|---:|---:|---:|---:|']
    for seq,short in zip(NAMES,SHORT):
        t=next((r for r in totals if r['dataset']==seq),None)
        q=next((r for r in actual_bd if r['dataset']==seq),None)
        lines.append(f"| {short} | {t['complete_repetitions'] if t else 0} | "+
            (f"{t['encode_delta_percent']:+.2f} | {t['decode_delta_percent']:+.2f}" if t else 'Đang đo | Đang đo')+' | '+
            (f"{q['bd_rate_percent']:+.3f} | {q['bd_psnr_db']:+.4f}" if q else 'Đang tính | Đang tính')+' |')
    lines+=['','Số âm ở Δ encode/decode nghĩa là nhanh hơn. Δ thời gian tính từ tổng thời gian R0–R4 của các repetition đầy đủ.',
        'Đây là so sánh thời gian tổng thể của hai triển khai hiện tại. Encoder model gom block vào list rồi concatenate một lần; baseline gốc concatenate trong vòng lặp, nên không quy toàn bộ mức tiết kiệm cho riêng việc bỏ search rho.',
        'Thaidancer toàn cloud chứa 26 block train: kết quả development, không phải test độc lập. GPU được kiểm tra trước/sau mỗi stage; không có khóa độc quyền với người dùng khác.',
        '', '[Hai đường RD đã hoàn thành từ replay](reference_rd_d1.png) · [RD actual đang đo](actual_codec_rd_d1.png) · [Encode time](actual_encode_time.png) · [Decode time](actual_decode_time.png).',
        '[CSV thời gian theo rate](time_by_rate.csv) · [Thời gian theo sequence](time_by_sequence.csv) · [Tất cả lượt đo](runs.csv).']
    lines+=['', 'D2: [Bảng BD](actual_bd_d2.csv) · [Đồ thị](actual_codec_rd_d2.png) · [PDF](actual_codec_rd_d2.pdf). CITIUSP chưa có D2 trong dữ liệu benchmark.']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    hero='actual_codec_rd_d1' if len(primary)==50 else 'reference_rd_d1'
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60">'
        '<title>GPU codec timing benchmark</title><style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 20px}img{width:100%}</style>'
        f'<h1>Baseline / model mới — GPU benchmark: {len(runs)}/{planned} cặp</h1>'
        f'<p>{repetitions} lần chạy, đổi thứ tự baseline/model. Đo encode/decode thật. Thaidancer có chứa block train.</p>'
        f'<h2>{"Actual codec RD" if hero.startswith("actual") else "RD replay đã hoàn tất; benchmark codec đang chạy"}</h2>'
        f'<img src="{hero}.png"><p><a href="{hero}.pdf">PDF</a> · <a href="RESULTS.md">Bảng tổng hợp</a></p>'
        '<h2>D2 rate–distortion</h2><img src="actual_codec_rd_d2.png"><p><a href="actual_codec_rd_d2.pdf">PDF D2</a> · <a href="actual_bd_d2.csv">Bảng BD D2</a>. CITIUSP: D2 unavailable.</p>'
        '<h2>Nhìn rõ độ lệch D1</h2><img src="reference_delta_d1.png">'+
        ('<h2>Encode time</h2><img src="actual_encode_time.png"><h2>Decode time</h2><img src="actual_decode_time.png">' if len(times) else ''))
    print('BENCHMARK REPORT',len(runs),'/',planned,'pairs',flush=True)


if __name__=='__main__':
    main()
