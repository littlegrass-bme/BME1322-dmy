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
colors=['#7190aa','#7190aa','#087a5b']
fig,axs=plt.subplots(1,3,figsize=(14,4.85))
fig.subplots_adjust(left=.055,right=.986,top=.83,bottom=.218,wspace=.285)
x=np.arange(3)
panels=[
 ('(a)  初评准确率',100*a.correct/651,np.arange(73,78.1,1),a.correct,651),
 ('(b)  各折加权 AUROC',a.auc,np.linspace(.70,.76,7),None,None),
 ('(c)  固定 98 个名额的漏诊覆盖率',100*a.captured/88,np.arange(26,42.1,4),a.captured,88)]
for ax,(title,values,ticks,counts,n) in zip(axs,panels):
 lo,hi=ticks[0],ticks[-1]
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#8397a7',alpha=.22,lw=.8)
 ax.bar(x,values.to_numpy()-lo,bottom=lo,width=.56,color=colors)
 ax.set(xlim=(-.53,2.53),ylim=(lo,hi))
 ax.set_xticks(x,labels,fontsize=11.5)
 ax.set_yticks(ticks,[f'{t:.2f}' if n is None else f'{t:.0f}%' for t in ticks])
 ax.tick_params(axis='x',length=0,pad=8,colors='#24394a')
 ax.tick_params(axis='y',length=3,colors='#475b6c',labelsize=10)
 for edge in ('left','bottom'):
  ax.spines[edge].set_color('#889aaa')
  ax.spines[edge].set_linewidth(.8)
 ax.set_title(title,fontsize=13,loc='left',color='#19354b',weight='bold',pad=15)
 for i,v in enumerate(values):
  ink='#06634b' if i==2 else '#263f54'
  ax.annotate(f'{v:.4f}' if n is None else f'{v:.1f}%',(i,v),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',weight='bold',color=ink,fontsize=12.5)
  if n:
   ax.annotate(f'{int(counts.iloc[i])}/{n}',(i,v),xytext=(0,-9),textcoords='offset points',ha='center',va='top',fontsize=10.5,color='white',weight='bold')
 ax.get_xticklabels()[-1].set_color('#06634b')
 ax.get_xticklabels()[-1].set_weight('bold')
fig.text(.055,.048,'各图纵轴均从非零值起始，刻度不同。图 (a)、(b) 使用全部 651 例，图 (c) 显示 88 例初筛漏诊中进入复核名单的比例。',fontsize=10.5,color='#485e70')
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

