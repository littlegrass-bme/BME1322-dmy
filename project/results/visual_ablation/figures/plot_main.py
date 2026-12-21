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


fig,ax=plt.subplots(figsize=(13.8,4.95))
ax.set(xlim=(0,13.8),ylim=(0,4.95))
ax.axis('off')
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
def node(x,y,w,title,sub,color='#42637d',fill='white'):
 ax.add_patch(FancyBboxPatch((x-w/2,y-.49),w,.98,boxstyle='round,pad=0,rounding_size=.06',lw=1.2,edgecolor=color,facecolor=fill))
 ax.text(x,y+.17,title,ha='center',va='center',fontsize=12.5,weight='bold',color=color)
 ax.text(x,y-.19,sub,ha='center',va='center',fontsize=11,color='#24394a')
def edge(*points):
 for a,b in zip(points,points[1:]):
  assert a[0]==b[0] or a[1]==b[1]
 ax.plot(*zip(*points),color='#586f80',lw=1.3,solid_capstyle='butt',solid_joinstyle='miter')
 ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,lw=1.3,color='#586f80',shrinkA=0,shrinkB=0))
r=df.loc['chosen_5']
assert [r.n-r.gray,r.gray,r.exits,r.exit_correct,r.fixed,r.spoiled,r.cap,r.finished_correct,r.finished]==[535,116,74,56,25,10,42,481,609]
green='#087a5b'
node(1.32,2.7,2.28,'全队列初评','651 例')
node(4.67,4.13,2.7,'直接结案','535 例 · 判对 425 例')
node(4.67,1.73,2.7,'进入灰区','116 例 · 最多补查两次')
node(8.46,2.7,2.94,'补查后退出灰区','74 例 · 判对 56 例')
node(8.46,.76,2.94,'转交医生','42 例 · 仍在灰区','#a85a42','#fffaf6')
node(12.05,4.13,3.08,'自动结案 609 例','判对 481 例（79.0%）',green,'#f0f8f5')
edge((2.46,2.7),(2.9,2.7),(2.9,4.13),(3.32,4.13))
edge((2.9,2.7),(2.9,1.73),(3.32,1.73))
edge((6.02,1.73),(6.5,1.73),(6.5,2.7),(6.99,2.7))
edge((6.5,1.73),(6.5,.76),(6.99,.76))
edge((6.02,4.13),(10.51,4.13))
edge((9.93,2.7),(12.05,2.7),(12.05,3.64))
ax.text(10.58,1.65,'退出灰区的 74 例',fontsize=12,weight='bold',color='#233d51')
ax.text(10.58,1.16,'初评 41 例判对，补查后 56 例',fontsize=10.7,color='#233d51')
ax.text(10.58,.70,'纠正 25 例，改错 10 例',fontsize=10.7,color='#233d51')
ax.text(10.58,.25,'准确率提高 20.3 个百分点',fontsize=10.7,color=green)
fig.savefig(project/'figures/fig3_closed_loop_flow.png',dpi=300,facecolor='white')
plt.close(fig)

# FairCal paired comparison with identical visual inputs.
m=pd.read_csv(project/'results/visual_ablation/visual_base/metrics.csv')
m=m[m.arm=='dynamic_narrow_platt'].set_index('fair').sort_index()
assert m.index.tolist()==[0,1] and (m.correct+m.fn+m.fp==651).all()
groups=pd.read_csv(project/'results/scale_groups.csv')
g=groups[(groups.arm=='chosen_5')&groups.group.astype(str).isin(['12','34','56'])].sort_values('group')
fig,axes=plt.subplots(1,2,figsize=(12,4.65))
fig.subplots_adjust(left=.065,right=.985,top=.795,bottom=.195,wspace=.20)
for ax,prefix,title,den,lo,hi,step in [
 (axes[0],'acc','(a)  组内准确率',g.n.to_numpy(),68,84,4),
 (axes[1],'sens','(b)  恶性敏感度',(g.tp+g.fn).to_numpy(),35,75,10)]:
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.7,color='#7891a2',alpha=.22)
 for fc,col,label in [(0,'#7190aa','关闭 FairCal'),(1,'#087a5b','开启 FairCal')]:
  rates=m.loc[fc,[prefix+i for i in ('12','34','56')]].values.astype(float)
  hits=np.rint(rates*den).astype(int)
  np.testing.assert_allclose(hits/den,rates)
  pos=np.arange(3)+(fc-.5)*.407
  ax.bar(pos,100*rates-lo,bottom=lo,width=.375,color=col,label=label)
  for xx,r,h,n in zip(pos,rates,hits,den):
   ax.annotate(f'{r:.1%}',(xx,r*100),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=11.5,weight='bold',color='#263f54' if fc==0 else '#06634b')
   ax.annotate(f'{h}/{n}',(xx,r*100),xytext=(0,-8),textcoords='offset points',ha='center',va='top',fontsize=9.0,weight='bold',color='white')
 ax.set(xlim=(-.55,2.55),ylim=(lo,hi))
 ax.set_yticks(np.arange(lo,hi+1,step),[f'{v}%' for v in range(lo,hi+1,step)])
 ax.set_xticks(range(3),['浅肤色  I–II','中等肤色  III–IV','深肤色  V–VI'])
 ax.tick_params(axis='x',length=0,pad=7)
 ax.tick_params(axis='y',length=3,labelsize=10)
 ax.spines[['bottom','left']].set_color('#889aaa')
 ax.set_title(title,loc='left',weight='bold',fontsize=13,color='#19354b',pad=12)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=11.5)
fig.text(.065,.045,'两图纵轴均从非零值起始。左图分母为各组全部病例，右图分母为各组病理确诊的恶性病例。',color='#485e70',fontsize=10.5)
fig.savefig(project/'figures/fig4_faircal_groups.png',dpi=300,facecolor='white')
plt.close(fig)
