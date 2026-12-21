from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

project=Path(__file__).resolve().parents[3]
df=pd.read_csv(project/'results/scale_summary.csv').set_index('arm')
names=['resnet_0','vit_0','stack_0','half_0','chosen_5']
labels=['ResNet50','ViT-B/16','视觉堆叠','等权融合','SkinGuard']
a=df.loc[names]
assert a.n.eq(651).all() and a.correct.tolist()==[485,496,498,505,491]
assert a.captured.tolist()==[27,28,29,33,33] and a.pool_fn.eq(88).all() and a.k.eq(98).all()
import runpy
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('paper_style.py'))).items() if k.isupper()})
colors=['#5d85a6','#3f6585','#8198ac','#607e94',GREEN]

def axis_break(ax):
 # Parallel diagonal strokes, with a white gap over the truncated spine.
 for y in (.035,.061):
  for ink,width in [('white',4.0),(INK,1.5)]:
   ax.plot([-.016,.016],[y-.009,y+.009],transform=ax.transAxes,
           color=ink,lw=width,clip_on=False,zorder=8,solid_capstyle='butt')

fig,axs=plt.subplots(1,3,figsize=(14,5.5))
fig.subplots_adjust(left=.055,right=.986,top=.85,bottom=.23,wspace=.285)
x=np.arange(len(names))
panels=[
 ('(a)  初评准确率',100*a.correct/651,np.arange(73,79.1,1),a.correct,651),
 ('(b)  各折加权 AUROC',a.auc,np.linspace(.70,.76,7),None,None),
 ('(c)  固定 98 个名额的漏诊覆盖率',100*a.captured/88,np.arange(26,42.1,4),a.captured,88)]
for ax,(title,values,ticks,counts,n) in zip(axs,panels):
 lo,hi=ticks[0],ticks[-1]
 axis_break(ax)
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#8397a7',alpha=.22,lw=.8)
 ax.bar(x,values.to_numpy()-lo,bottom=lo,width=.62,color=colors)
 ax.set(xlim=(-.53,len(names)-.47),ylim=(lo,hi))
 ax.set_xticks(x,labels,fontsize=LABEL,rotation=32,ha="right",rotation_mode="anchor")
 ax.set_yticks(ticks,[f'{t:.2f}' if n is None else f'{t:.0f}%' for t in ticks])
 ax.tick_params(axis='x',length=0,pad=8,colors=INK)
 ax.tick_params(axis='y',length=3,colors=INK,labelsize=LABEL)
 for edge in ('left','bottom'):
  ax.spines[edge].set_color('#889aaa')
  ax.spines[edge].set_linewidth(.8)
 ax.set_title(title,fontsize=TITLE,loc='left',color=INK,weight='bold',pad=15)
 for i,v in enumerate(values):
  ink=GREEN if i==len(names)-1 else INK
  ax.annotate(f'{v:.4f}' if n is None else f'{v:.1f}%',(i,v),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',weight='bold',color=ink,fontsize=LABEL)
 ax.get_xticklabels()[-1].set_color(GREEN)
 ax.get_xticklabels()[-1].set_weight('bold')
fig.savefig(project/'figures/fig2_baseline_comparison.png',dpi=300,facecolor='white');plt.close(fig)


fig,ax=plt.subplots(figsize=(14,4.95))
ax.set(xlim=(0,13.8),ylim=(0,4.95))
ax.axis('off')
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
def node(x,y,w,title,sub,color=INK,fill='white'):
 if fill=='white':
  fill={GREEN:'#def3eb',AMBER:'#fff0de'}.get(color,'#e8f1f8')
 ax.add_patch(FancyBboxPatch((x-w/2,y-.49),w,.98,boxstyle='round,pad=0,rounding_size=.06',lw=1.2,edgecolor=color,facecolor=fill))
 ax.text(x,y+.17,title,ha='center',va='center',fontsize=TITLE,weight='bold',color=color)
 ax.text(x,y-.19,sub,ha='center',va='center',fontsize=BODY,color=INK)
def edge(*points):
 for a,b in zip(points,points[1:]):
  assert a[0]==b[0] or a[1]==b[1]
 ax.plot(*zip(*points),color=BLUE,lw=1.3,solid_capstyle='butt',solid_joinstyle='miter')
 ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,lw=1.3,color=BLUE,shrinkA=0,shrinkB=0))
r=df.loc['chosen_5']
assert [r.n-r.gray,r.gray,r.exits,r.exit_correct,r.fixed,r.spoiled,r.cap,r.finished_correct,r.finished]==[535,116,74,56,25,10,42,481,609]
green=GREEN
node(1.32,2.7,2.28,'全队列初评','651 例')
node(4.67,4.13,2.7,'直接结案','535 例 · 判对 425 例')
node(4.67,1.73,2.7,'进入灰区','116 例 · 最多补查两次')
node(8.46,2.7,2.94,'补查后退出灰区','74 例 · 判对 56 例')
node(8.46,.76,2.94,'转交医生','42 例 · 仍在灰区',AMBER,'#fffaf6')
node(12.05,4.13,3.08,'自动结案 609 例','判对 481 例（79.0%）',green,'#f0f8f5')
edge((2.46,2.7),(2.9,2.7),(2.9,4.13),(3.32,4.13))
edge((2.9,2.7),(2.9,1.73),(3.32,1.73))
edge((6.02,1.73),(6.5,1.73),(6.5,2.7),(6.99,2.7))
edge((6.5,1.73),(6.5,.76),(6.99,.76))
edge((6.02,4.13),(10.51,4.13))
edge((9.93,2.7),(12.05,2.7),(12.05,3.64))
ax.text(10.58,1.65,'退出灰区的 74 例',fontsize=TITLE,weight='bold',color=INK)
ax.text(10.58,1.16,'初评 41 例判对，补查后 56 例',fontsize=BODY,color=INK)
ax.text(10.58,.70,'纠正 25 例，改错 10 例',fontsize=BODY,color=INK)
ax.text(10.58,.25,'准确率提高 20.3 个百分点',fontsize=BODY,color=green)
fig.savefig(project/'figures/fig3_closed_loop_flow.png',dpi=300,facecolor='white')
plt.close(fig)

# Routing protocol. The separate judge arm uses a rank-based boundary.
fig,ax=plt.subplots(figsize=(14,5.75))
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
ax.set(xlim=(0,13.8),ylim=(0,5.65))
ax.axis('off')
def tag(x,y,label,ink=INK):
 ax.text(x,y,label,ha='center',va='center',fontsize=BODY,color=ink,weight='bold')
node(1.45,3.32,2.72,'初评','目标图 + 首批参照')
node(5.04,3.32,2.82,'第一次补查','全图 + 新 DDI 参照')
node(8.74,3.32,2.90,'第二次补查','中央区域 + PAD 参照')
node(12.33,3.32,2.67,'人工交接 · cap','医生复核并签署结论',AMBER)
node(5.04,5.02,3.25,'自动结案','保存判断及历次证据',GREEN)
for start,end,label in [(2.81,3.63,'灰区'),(6.45,7.29,'灰区'),(10.19,10.995,'灰区')]:
 edge((start,3.32),(end,3.32))
 ax.text((start+end)/2,3.62,label,ha='center',va='center',color=AMBER,weight='bold',fontsize=BODY,bbox=dict(boxstyle='round,pad=.19',fc='#fff0de',ec='none'))
edge((1.45,3.81),(1.45,5.02),(3.415,5.02))
edge((5.04,3.81),(5.04,4.53))
edge((8.74,3.81),(8.74,5.02),(6.665,5.02))
for x,y in [(2.42,5.26),(5.78,4.18),(7.69,5.26)]:
 tag(x,y,'灰区外',GREEN)
ax.add_patch(FancyBboxPatch((.1,.12),13.55,2.08,boxstyle='round,pad=0,rounding_size=.07',ec=BLUE,fc='white',lw=1,ls='--'))
tag(2.08,1.93,'独立策略对照 · 不计入主流程',BLUE)
node(2.1,.94,3.46,'补查前评阅','当前分数轨迹和参照证据')
node(7,.94,3.35,'继续补查','更新分数后复核边界')
node(11.80,.94,3.32,'提前转交 · early refer','交给医生复核',AMBER)
edge((3.83,.94),(5.325,.94))
tag(4.58,1.18,'继续')
edge((3.83,1.23),(4.08,1.23),(4.08,1.75),(11.80,1.75),(11.80,1.43))
tag(8,1.98,'评阅器预计末轮仍在边界带内并返回有效转交指令',AMBER)
fig.savefig(project/'figures/fig2_review_protocol.png',dpi=300)
plt.close(fig)

# FairCal paired comparison with identical visual inputs.
m=pd.read_csv(project/'results/visual_ablation/visual_base/metrics.csv')
m=m[m.arm=='dynamic_narrow_platt'].set_index('fair').sort_index()
assert m.index.tolist()==[0,1] and (m.correct+m.fn+m.fp==651).all()
groups=pd.read_csv(project/'results/scale_groups.csv')
g=groups[(groups.arm=='chosen_5')&groups.group.astype(str).isin(['12','34','56'])].sort_values('group')
fig,axes=plt.subplots(1,2,figsize=(14,4.65))
fig.subplots_adjust(left=.065,right=.985,top=.795,bottom=.13,wspace=.20)
for ax,prefix,title,den,lo,hi,step in [
 (axes[0],'acc','(a)  组内准确率',g.n.to_numpy(),68,84,4),
 (axes[1],'sens','(b)  恶性敏感度',(g.tp+g.fn).to_numpy(),35,75,10)]:
 axis_break(ax)
 ax.set_axisbelow(True)
 ax.grid(axis='y',lw=.7,color='#7891a2',alpha=.22)
 for fc,col,label in [(0,BLUE,'关闭 FairCal'),(1,GREEN,'开启 FairCal')]:
  rates=m.loc[fc,[prefix+i for i in ('12','34','56')]].values.astype(float)
  hits=np.rint(rates*den).astype(int)
  np.testing.assert_allclose(hits/den,rates)
  pos=np.arange(3)+(fc-.5)*.407
  ax.bar(pos,100*rates-lo,bottom=lo,width=.389,color=col,label=label)
  for xx,r,h,n in zip(pos,rates,hits,den):
   ax.annotate(f'{r:.1%}',(xx,r*100),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=BODY,weight='bold',color=INK if fc==0 else GREEN)
   ax.annotate(f'{h}/{n}',(xx,r*100),xytext=(0,-8),textcoords='offset points',ha='center',va='top',fontsize=LABEL,weight='bold',color='white')
 ax.set(xlim=(-.55,2.55),ylim=(lo,hi))
 ax.set_yticks(np.arange(lo,hi+1,step),[f'{v}%' for v in range(lo,hi+1,step)])
 ax.set_xticks(range(3),['浅肤色  I–II','中等肤色  III–IV','深肤色  V–VI'])
 ax.tick_params(axis='x',length=0,pad=7)
 ax.tick_params(axis='y',length=3,labelsize=LABEL)
 ax.spines[['bottom','left']].set_color('#889aaa')
 ax.set_title(title,loc='left',weight='bold',fontsize=TITLE,color=INK,pad=12)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=BODY)
fig.savefig(project/'figures/fig4_faircal_groups.png',dpi=300,facecolor='white')
plt.close(fig)


# Each line uses the actual round probability. The cut is distinct from the gray band.
cases=pd.read_csv(project/'results/case_trajectories.csv')
fig,axes=plt.subplots(1,2,figsize=(14,4.8),sharey=True)
fig.subplots_adjust(left=.065,right=.985,bottom=.14,top=.76,wspace=.14)
for ax,(case,rows),outcome in zip(axes,cases.groupby('case'),['退出灰区，判为良性','仍在灰区，转交医生']):
 ax.axhspan(35,65,facecolor='#fff1df')
 for level in [35,65]:
  ax.axhline(level,color=AMBER,lw=.95,ls=':')
 ax.plot(rows['round'],rows.p*100,zorder=4,color=GREEN,lw=2.2,marker='o',ms=7,label='恶性概率')
 ax.plot(rows['round'],rows.cut*100,color=BLUE,lw=1.4,ls='--',marker='s',ms=5,label='当轮分类阈值')
 for row in rows.itertuples():
  low=row.p<.35 or row.p>.57
  ax.annotate(f'{row.p:.1%}',(row.round,row.p*100),xytext=(0,-10 if low else 9),textcoords='offset points',ha='center',va='top' if low else 'bottom',color=GREEN,weight='bold',fontsize=BODY)
 ax.set(xlim=(-.24,2.24),ylim=(20,72),xticks=[0,1,2],xticklabels=['初评','第一次补查','第二次补查'])
 ax.set_yticks([20,35,50,65],[f'{v}%' for v in [20,35,50,65]])
 ax.tick_params(axis='y',labelleft=True)
 ax.set_title(f'DDI_{case}    {outcome}',loc='left',pad=10)
handles,labels=axes[0].get_legend_handles_labels()
from matplotlib.patches import Patch
fig.legend(handles+[Patch(facecolor='#fff1df',edgecolor=AMBER,lw=.8)],labels+['补查灰区'],loc='upper center',ncol=3)
fig.savefig(project/'figures/fig4_case_trajectories.png',dpi=300)
plt.close(fig)
