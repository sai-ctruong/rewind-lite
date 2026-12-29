from pathlib import Path
import json
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=json.loads((p/'results.json').read_text(encoding='utf8'))['summary']
fig,axes=plt.subplots(1,3,figsize=(11,4))
for ax,k,title in zip(axes,['R1','R5','mIoU'],['R@1 tại tIoU ≥ 0,5','R@5 tại tIoU ≥ 0,5','mIoU hạng nhất']):
    vals=[a[k] for a in s]
    bars=ax.barh(range(4),vals,color=['#8398ae']*3+['#007469'],height=.58)
    ax.set_yticks(range(4),[a['method'] for a in s] if ax==axes[0] else [])
    ax.invert_yaxis()
    ax.set_xlim(0,max(vals)*1.38)
    ax.set_title(title,pad=14)
    ax.bar_label(bars,labels=[(f'{v:.3f}' if k=='mIoU' else f'{v:.2%}').replace('.',',') for v in vals],padding=4)
    ax.set_xticks([]);ax.tick_params(length=0);ax.spines[:].set_visible(False)
fig.suptitle('Rewind và cửa sổ cố định trên 60 truy vấn Dev',fontsize=16,weight='bold')
fig.text(.5,.04,'SigLIP2 tiếng Việt • Biết trước video nguồn • Tắt YOLOv8n • Tối đa 5 đoạn mỗi câu',ha='center')
fig.subplots_adjust(left=.11,right=.98,top=.75,bottom=.14)
plt.savefig(p/'Fixed_Window.png',dpi=230)
