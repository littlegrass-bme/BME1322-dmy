from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

project=Path(__file__).resolve().parents[3]
df=pd.read_csv(project/'results/scale_summary.csv').set_index('arm')
names=['resnet_0','vit_0','chosen_5']; labels=['ResNet50','ViT-B/16','SkinGuard']
a=df.loc[names]
assert a.n.eq(651).all() and a.correct.tolist()==[485,496,491]
assert a.captured.tolist()==[27,28,33] and a.pool_fn.eq(88).all() and a.k.eq(98).all()
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
colors=['#7092a9','#7092a9','#087a5b'];fig,axs=plt.subplots(1,3,figsize=(13.7,4.8),gridspec_kw={'width_ratios':[1.1,1.1,1]})
y=np.arange(3)
for ax,values,title,fmt,xmax in [(axs[0],a.correct/651*100,'初评准确率（651 例）',lambda i,v:f'{int(a.correct.iloc[i])}/651  ({v:.1f}%)',100),(axs[1],a.auc,'各折加权 AUROC',lambda i,v:f'{v:.4f}',1),(axs[2],a.captured/88*100,'共同漏检覆盖（98 个名额）',lambda i,v:f'{int(a.captured.iloc[i])}/88  ({v:.1f}%)',100)]:
 ax.barh(y,values,color=colors,height=.52);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,xmax*1.30);ax.set_title(title,fontsize=12,weight='bold',pad=13);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.set_xticks([])
 for i,v in enumerate(values):ax.text(v+xmax*.025,i,fmt(i,v),va='center',fontsize=10.5)
fig.text(.08,.04,'主流程初评：漏诊 85 例，误报 75 例。共同漏检覆盖的分母为共同候选池中的 88 例。',fontsize=10,color='#465466')
fig.subplots_adjust(left=.105,right=.98,top=.84,bottom=.20,wspace=.46)
fig.savefig(project/'figures/fig2_baseline_comparison.png',dpi=300,facecolor='white');plt.close(fig)

fig,ax=plt.subplots(figsize=(13.7,5.7));ax.set(xlim=(0,13.7),ylim=(0,5.7));ax.axis('off')
def box(x,y,w,h,title,sub,color='#42637d',fill='#f5f8fa'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.08',linewidth=1.5,edgecolor=color,facecolor=fill));ax.text(x+w/2,y+h*.65,title,ha='center',va='center',fontsize=12,weight='bold',color=color);ax.text(x+w/2,y+h*.3,sub,ha='center',va='center',fontsize=11,color='#273648')
def arrow(x1,y1,x2,y2,color='#637486'):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,linewidth=1.4,color=color))
box(5.4,4.7,2.9,.75,'总队列','651 例')
box(.7,3.1,3,.85,'直接结案','535 例（82.2%）','#087a5b','#f0f8f5')
box(5.35,3.1,3,.85,'低置信度补查','116 例（17.8%）')
box(4.0,1.25,3.2,.95,'补查后退出','74 例，41/74 → 56/74','#42637d')
box(8.0,1.25,2.8,.95,'交接医生','42 例','#a85a42','#fcf7f5')
box(.5,.15,3.3,.8,'自动结案','481/609（79.0%）','#087a5b','#f0f8f5')
arrow(6.85,4.7,2.2,3.97);arrow(6.85,4.7,6.85,3.97);arrow(6.55,3.1,5.6,2.22);arrow(7.2,3.1,9.4,2.22);arrow(2.2,3.1,2.15,.97);arrow(4.8,1.25,3.65,.55)
ax.text(9.0,5.25,'补查退出组的同分母比较',fontsize=12,weight='bold',color='#26384a')
ax.text(9.0,4.82,'初评 55.4%  →  补查后 75.7%',fontsize=12,color='#26384a')
ax.text(9.0,4.40,'纠正 25 例，改错 10 例',fontsize=11,color='#26384a')
fig.savefig(project/'figures/fig3_closed_loop_flow.png',dpi=300,facecolor='white',bbox_inches='tight');plt.close(fig)

