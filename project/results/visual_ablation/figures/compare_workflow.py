"""Rebuild matched baseline and stage aggregates from locked out-of-fold predictions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parents[3]
ROOT=P.parents[2]

def rebuild(oof, visual, rf, arm):
    x=pd.read_csv(oof); x=x[(x.arm==arm)&(x.fair==1)].copy().set_index('id',verify_integrity=True).sort_index()
    assert len(x)==651 and x.y.sum()==166
    v=pd.read_csv(visual); r=pd.read_csv(rf); r=r[r.model=='M3a'].set_index('DDI_ID',verify_integrity=True).sort_index()
    assert r.index.equals(x.index) and np.array_equal(r.malignant,x.y) and np.array_equal(r.skin_tone,x.skin)
    models={'M3a':(r.prob,r.pred_tau80)}
    for name,key in [('ResNet50','resnet_platt'),('ViT-B/16','vit_platt')]:
        t=v[(v.arm==key)&(v.fair==1)].set_index('id',verify_integrity=True).sort_index()
        assert t.index.equals(x.index) and np.array_equal(t.y,x.y) and np.array_equal(t.skin,x.skin)
        assert np.array_equal(t.fold.str.replace('cv','',regex=False).astype(int)-1,x.fold)
        models[name]=(t.prob,t.pred)
    x['final_prob']=np.where(x.p2_used,x.p2,np.where(x.p1_used,x.p1,x.prob))
    models['SkinGuard']=(x.final_prob,x['last'])
    rows=[]; auto=~x.handoff
    for name,(score,pred) in models.items():
        for cohort,mask in [('all',np.ones(len(x),bool)),('auto',auto.to_numpy())]:
            if name=='SkinGuard' and cohort=='all':continue
            y=x.y.to_numpy()[mask]; h=np.asarray(pred)[mask]; s=np.asarray(score)[mask]; skin=x.skin.to_numpy()[mask]
            fn=int(((h==0)&(y==1)).sum());fp=int(((h==1)&(y==0)).sum())
            row=dict(model=name,cohort=cohort,n=len(y),correct=int((h==y).sum()),fn=fn,fp=fp,auc=roc_auc_score(y,s))
            row.update({f'sens{g}':float(h[(y==1)&(skin==g)].mean()) for g in (12,34,56)})
            rows.append(row)
    stage=[]
    for g in (12,34,56):
        m=auto&(x.skin==g)&(x.y==1); t=x[m]; idx=t.index
        initial=t.pred.astype(int); after1=np.where(t.p1_used,t.p1>=t.cut1,initial).astype(int); after2=np.where(t.p2_used,t.p2>=t.cut2,after1).astype(int)
        assert np.array_equal(after2,t['last'])
        stage.append(dict(group=g,malignant=len(t),resnet_platt=int(models['ResNet50'][1].loc[idx].sum()),vit_platt=int(models['ViT-B/16'][1].loc[idx].sum()),preset=int(initial.sum()),entered1=int(t.p1_used.sum()),gained1=int(((initial==0)&(after1==1)).sum()),lost1=int(((initial==1)&(after1==0)).sum()),after1=int(after1.sum()),entered2=int(t.p2_used.sum()),gained2=int(((after1==0)&(after2==1)).sum()),lost2=int(((after1==1)&(after2==0)).sum()),after2=int(after2.sum())))
    pd.DataFrame(rows).to_csv(P/'results/workflow_comparison.csv',index=False)
    pd.DataFrame(stage).to_csv(P/'results/matched_malignant_stages.csv',index=False)
    print('arm',arm,'auto',int(auto.sum()),'handoff',int(x.handoff.sum()))
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(stage).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arm',default='preset',choices=['B','BQ','preset','joint']);a.add_argument('--oof',type=Path,default=ROOT/'SkinGuard_latest_phase9/.runtime/experiments/expanded41/oof.csv');a.add_argument('--visual',type=Path,default=ROOT/'SkinGuard_ablation/visual_base/oof.csv');a.add_argument('--rf',type=Path,default=Path('D:/大三上/医学统计与数据分析/project/outputs/ddi/predictions/oof_probabilities.csv'));p=a.parse_args();rebuild(p.oof,p.visual,p.rf,p.arm)
