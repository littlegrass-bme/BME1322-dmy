"""Reconstruct the four reported cases and the matched subgroup counts offline.

Run with paths to the authorized SkinGuard .runtime directory and ddi_metadata.csv.
Only scores, dataset indices and source diagnosis codes are exported. No image is read.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit


def read(path):
    return json.loads(path.read_bytes())


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def linear(m, x):
    return float(np.dot(m['weights'], x) + m['intercept'])


def nearest(sim, labels, keys, allowed):
    pairs = []
    for label in (1, 0):
        pool = allowed[labels[allowed] == label]
        pairs.append(pool[np.lexsort((keys[pool], -sim[pool]))][:2])
    return np.array(pairs).T.ravel()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(runtime, metadata, out):
    p = runtime/'experiments/p0_neighbor_scan_20261217/scale_private.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == '900b509564285fbf1023528210c7a7381b4245f58563e397c2a10cfc3318c350'
    scale = read(p)
    records = {r['id']: r for r in scale['rows']}
    with metadata.open(encoding='utf-8-sig') as f:
        meta = {int(r['DDI_ID']): r for r in csv.DictReader(f)}
    studio = runtime/'video/revision4'
    archive = read(studio/'visual_bound.json')

    def embeddings(name):
        bank = read(studio/f'{name}_bio.json')
        path = studio/f'{name}_bio.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == bank['file']
        with np.load(path) as data:
            a = data['emb'].astype(float)
        return bank['entries'], norm(a[:,0]+a[:,1]), norm(a[:,2])

    ddi, full, central = embeddings('ddi')
    pad, pf, pc = embeddings('pad')
    ids = np.array([r['id'] for r in ddi])
    index = {i:k for k,i in enumerate(ids)}
    assert len(index) == len(records) == 651 and len(pad)==1240
    labels = np.array([int(meta[i]['malignant'].lower()=='true') for i in ids])
    assert labels.sum() == 166
    py = np.array([r['y'] for r in pad])
    with np.load(runtime/'phase11/features.npz') as f:
        assert np.array_equal(f['ddi_ids'],ids)
        classic = norm(np.hstack([norm(f[k].astype(float)) for k in ['vit_tta','resnet_tta']]))
    target, external = norm(full+central), norm(pf+pc)

    def route(r):
        path = [r['arms']['chosen_5']]
        for step in r['later']['complete']:
            if not path[-1]['gray']:
                break
            path.append(step)
        return path

    paths = {i:route(r) for i,r in records.items()}
    auto = [i for i,t in paths.items() if not t[-1]['gray']]
    assert len(auto)==609
    assert sum(len(t)==1 and not t[0]['positive'] and labels[index[i]] for i,t in paths.items())==82
    assert [i for i in sorted(auto) if labels[index[i]] and not paths[i][0]['positive'] and paths[i][-1]['positive']]==[478]
    groups = []
    for g in ('12','34','56'):
        subset = [i for i in auto if meta[i]['skin_tone']==g and labels[index[i]]]
        row = dict(group=g,malignant=len(subset))
        for arm in ['resnet_0','vit_0','chosen_0','chosen_5']:
            row[arm] = sum(records[i]['arms'][arm]['positive'] for i in subset)
        for j in (1,2):
            pairs = [(paths[i][j-1]['positive'],paths[i][j]['positive']) for i in subset if len(paths[i])>j]
            row[f'entered{j}']=len(pairs)
            row[f'gained{j}']=pairs.count((False,True))
            row[f'lost{j}']=pairs.count((True,False))
            row[f'after{j}']=sum(paths[i][min(j,len(paths[i])-1)]['positive'] for i in subset)
        groups.append(row)

    rows, references, effects = [], [], []
    for case in [140,479,7,478]:
        rec=records[case]
        fold=rec['fold']
        v=archive['folds'][fold]
        cfg=scale['settings'][fold]
        i=index[case]
        lib=np.array([index[k] for k in v['F']])
        assert case in v['E'] and i not in lib
        vis=next(x for x in v['rows'] if x['id']==case)
        with np.load(runtime/'phase11'/fold/'vision.npz') as a:
            numeric=float(a['stack'][i,0])
        sim0=classic@classic[i]
        first=nearest(sim0,labels,ids,lib)
        assert ids[first].tolist()==vis['refs0']
        sim1=full@full[i]
        second=nearest(sim1,labels,ids,lib[~np.isin(lib,first)])
        sim2=external@target[i]
        third=nearest(sim2,py,np.arange(len(py)),np.arange(len(py)))
        groups_of_refs=[(first,sim0),(second,sim1),(third,sim2)]
        gaps=[float((s[k[::2]]-s[k[1::2]]).mean()) for k,s in groups_of_refs]
        assert abs(gaps[0]-rec['g'])<1e-10
        x=[numeric,linear(v['heads']['1'],full[i]),gaps[1],linear(v['heads']['3'],central[i]),
           linear(archive['pad_model'],target[i]),gaps[2]]
        if 'x' in vis:
            np.testing.assert_allclose(x,vis['x'],atol=1e-8)
        b=expit(linear(cfg['platt']['chosen'],[logit(rec['vraw'])]))
        q=expit(linear(cfg['gap'],[gaps[0]]))
        assert abs(q-rec['q'])<1e-10
        for j,state in enumerate(paths[case]):
            lock=cfg['locks']['chosen_5'] if j==0 else v['lock'][j-1]
            delta=lock['cal']['delta'][rec['est']]
            if not j:
                raw=logit(.95*b+.05*q)
                effects.append(dict(case=case,round=j,B=b,Q=q,offset=-delta,precal=.95*b+.05*q,
                                    intercept='',numeric='',full='',ddi_gap='',central='',external='',pad_gap=''))
            else:
                m=lock['fusion']
                raw=linear(m,x[:len(m['weights'])])
                parts=np.pad(np.array(m['weights'])*x[:len(m['weights'])],(0,6-len(m['weights'])))
                effects.append(dict(case=case,round=j,B='',Q='',offset=-delta,precal=expit(raw),
                                    intercept=m['intercept'],numeric=parts[0],full=parts[1],ddi_gap=parts[2],
                                    central=parts[3],external=parts[4],pad_gap=parts[5]))
            assert abs(expit(raw-delta)-state['p'])<1e-8 and bool(state['p']>=lock['cut'])==state['positive']
            refs,sim=groups_of_refs[j]
            source='DDI' if j<2 else 'PAD'
            rr=dict(case=case,round=j,p=state['p'],cut=lock['cut'],source=source)
            for field,k in zip(['mal1','ben1','mal2','ben2'],refs):
                no=int(ids[k]) if j<2 else int(k)
                dx=meta[no]['disease'] if j<2 else pad[k]['label']
                if 'refs' in vis:
                    old=vis['refs'][j][len(rr)-5]
                    assert old['id']==no and abs(old['sim']-sim[k])<1e-9 and old['dx']==dx
                rr[field]=f'{no} ({sim[k]:.3f})'
                references.append(dict(case=case,round=j,source=source,ref=no,
                                       label='malignant' if field.startswith('mal') else 'benign',
                                       diagnosis=dx,cosine=float(sim[k])))
            rows.append(dict(**rr,gap=gaps[j],target_label='malignant' if labels[i] else 'benign',
                             target_diagnosis=meta[case]['disease'],positive=int(state['positive']),gray=int(state['gray'])))
    write_csv(out/'case_trajectories.csv',rows)
    write_csv(out/'case_references.csv',references)
    write_csv(out/'case_contributions.csv',effects)
    write_csv(out/'matched_malignant_stages.csv',groups)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('metadata',type=Path)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    main(args.runtime,args.metadata,args.out)
