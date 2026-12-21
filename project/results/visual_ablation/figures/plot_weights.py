"""Generate print figures and an offline 3D explorer from aggregate tables."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go

out=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--joint',type=Path,default=out.parent/'joint')
parser.add_argument('--visual',type=Path,default=out.parent/'visual_base')
args=parser.parse_args()
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],'font.size':10,'text.color':'#18354c','axes.edgecolor':'#9baab5','xtick.color':'#415b70','ytick.color':'#415b70','axes.labelcolor':'#18354c','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path'})
def save(fig,name):
 for ext in ['png','svg']:fig.savefig(out/(name+'.'+ext),dpi=300,facecolor='white')
 fig.savefig(out/(name+'_preview.png'),dpi=95)
 plt.close(fig)
tables={}
for f in (1,0):
 for arm,label in [('single','单图'),('five','五图')]:
  t=pd.read_csv(args.joint/f'{arm}_fair{f}_coarse.csv')
  assert len(t)==5151 and (t.V_bp+t.Q_min+t.B_min==10000).all()
  tables[label+' · FairCal '+('开' if f else '关')]=t
fig=plt.figure(figsize=(12,5.95))
fig.text(.045,.925,'三路权重如何影响初评准确率？',fontsize=17,weight='bold')
fig.text(.045,.861,'60 例配对探索   /   M2 视觉分 B   ·   近邻相似度 Q   ·   知识卡与图像判读 V   /   FairCal 开启',fontsize=11)
for j,(lab,t) in enumerate(list(tables.items())[:2]):
 ax=fig.add_axes([.032+j*.45,.144,.434,.652]);ax.set_aspect('equal');ax.axis('off')
 q=t.Q_min.values/10000;v=t.V_bp.values/10000;h=np.sqrt(3)/2
 z=ax.scatter(q+.5*v,h*v,c=t.correct/60*100,norm=Normalize(40,75),s=17,marker='h',cmap='viridis',linewidths=0,rasterized=True)
 for u in np.arange(.2,1,.2):
  for xx,yy in [([u/2,1-u/2],[h*u,h*u]),([u,.5+.5*u],[0,h*(1-u)]),([1-u,.5*(1-u)],[0,h*(1-u)])]:
   ax.plot(xx,yy,color='white',lw=.55,alpha=.55)
  ax.text(u,-.048,str(round(u*100)),ha='center',fontsize=8)
  ax.text(u/2-.022,h*u,str(round(u*100)),ha='right',fontsize=8)
 ax.plot([0,1,.5,0],[0,0,h,0],lw=.9,color='#344f64')
 ax.text(.5,h+.045,lab.split(' ·')[0]+' V 100%',ha='center',weight='bold',fontsize=12)
 ax.text(0,-.05,'B 100%',ha='center',weight='bold');ax.text(1,-.05,'Q 100%',ha='center',weight='bold')
 ax.set(xlim=(-.09,1.09),ylim=(-.082,1))
cb=fig.colorbar(z,cax=fig.add_axes([.933,.224,.012,.475]),ticks=range(40,76,5));cb.ax.set_title('准确率\n(%)',fontsize=10,pad=10)
fig.text(.045,.054,'每个点是一组配比，步长 1 个百分点。越靠近某个顶点，该项权重越高。两图共用色标，细扫结果见区间表。',fontsize=10)
save(fig,'weights_triangle')
s=pd.read_csv(args.visual/'selection_trace.csv.gz')
fig,ax=plt.subplots(figsize=(10,5.3));fig.subplots_adjust(left=.11,right=.76,bottom=.17,top=.78)
fig.text(.055,.91,'固定融合比例在五折中的表现',fontsize=17,weight='bold')
fig.text(.055,.84,'仅用 F 集折外预测选权   /   纵轴为各折相对最低对数损失的增量，越低越好',fontsize=11)
for (fold,t),color in zip(s[s.kind=='fixed'].groupby('fold'),['#00796b','#4058a5','#b05d20','#93518e','#637b98']):
 x=t.w12*100;y=t.logloss-t.logloss.min();i=y.idxmin()
 ax.plot(x,y,color=color,lw=1.75,label=f'{fold.upper()}    {x.loc[i]:.0f}% / {100-x.loc[i]:.0f}%')
 ax.scatter(x.loc[i],0,color=color,s=28,clip_on=False,zorder=4)
ax.grid(alpha=.16);ax.set_xlim(-1,101);ax.set_xlabel('ResNet50 权重 (%)     /     ViT 取剩余权重',labelpad=10);ax.set_ylabel('对数损失增量');ax.legend(title='各折 ResNet50 / ViT',loc='upper left',bbox_to_anchor=(1.01,1),frameon=False)
save(fig,'fixed_weights')
fig=go.Figure()
for j,(label,t) in enumerate(tables.items()):
 fig.add_trace(go.Scatter3d(x=t.Q_min/100,y=t.V_bp/100,z=t.correct/60*100,mode='markers',name=label,visible=j==0,
 marker=dict(size=3.2,color=t.fn,colorscale='Cividis',cmin=0,cmax=30,colorbar=dict(title='漏诊数',len=.7)),
 customdata=t[['B_min','correct','fn','fp','fn12','fn34','fn56']].to_numpy()/np.array([100,1,1,1,1,1,1]),
 hovertemplate='B %{customdata[0]}% · Q %{x}% · V %{y}%<br>判对 %{customdata[1]}/60 · 准确率 %{z:.1f}%<br>漏诊 %{customdata[2]} · 误报 %{customdata[3]}<br>浅 / 中 / 深组漏诊 %{customdata[4]} / %{customdata[5]} / %{customdata[6]}<extra></extra>'))
fig.update_layout(title='三路权重与初评结果  |  60 例探索 · M2 视觉基座',font=dict(family='Microsoft YaHei, sans-serif',color='#193950'),margin=dict(l=12,r=20,b=52,t=112),template='plotly_white',
 scene=dict(xaxis_title='近邻 Q (%)',yaxis_title='图文 V (%)',zaxis_title='准确率 (%)',zaxis=dict(range=[30,80]),aspectratio=dict(x=1,y=1,z=.7),uirevision='camera'),
 updatemenus=[dict(type='buttons',direction='right',x=0,y=1.10,xanchor='left',buttons=[dict(label=k,method='update',args=[{'visible':[i==j for i in range(4)]}]) for j,k in enumerate(tables)])],
 annotations=[dict(text='拖动旋转，悬停查值。B = 100% − Q − V。每组 5,151 个粗扫点，未用 E 集锁定部署权重。',showarrow=False,x=.5,y=-.05,xref='paper',yref='paper')])
fig.write_html(out/'weights_3d.html',include_plotlyjs=True,config={'displaylogo':False,'scrollZoom':True})
print([(k,t.correct.min(),t.correct.max()) for k,t in tables.items()])

