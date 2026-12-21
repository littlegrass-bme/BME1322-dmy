"""Audit knowledge-card use and frozen development vs. held-out errors. No API calls."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/'single_full'


def read(p):
    return json.loads(p.read_bytes())


def table(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def audit(d, out):
    sys.path.insert(0,str(HERE.parents[2]/'src/knowledge_lab_20261217'))
    from validate import verify_basics
    index = verify_basics()
    assert index['conditions']==78 and index['comparisons']==18
    kb = read(OUT/'knowledge.json')
    data = read(d/'inputs.json')
    manifest = read(d/'manifest.json')
    assert hashlib.sha256((OUT/'knowledge.json').read_bytes()).hexdigest()==manifest['kb']
    assert len(kb['traits'])==len({x['name'] for x in kb['traits']})==41
    assert len(kb['diseases'])==len({x['name'] for x in kb['diseases']})==80
    assert len(kb['skin_tones'])==19
    urls={u for r in kb['traits']+kb['diseases'] for u in r['urls']}|{r['url'] for r in kb['skin_tones']}
    sources=read(OUT/'sources.json')
    registered={s['url'] for s in sources.values()}
    assert urls<=registered and (len(sources),len(registered),len(urls))==(119,109,108)
    cards={r['id']:r for r in kb['traits']}
    keys={(r['id'],r['fold'],r['role']):r['forward'] for r in manifest['rows']}
    assert len(data)==len(keys)==1451
    uses=Counter()
    for r in data:
        assert len(r['refs'])==len(set(r['refs']))==4 and r['id'] not in r['refs']
        key=keys[r['id'],r['fold'],r['role']]
        receipt=read(d/'receipts'/(key+'.json'))
        assert receipt['key']==key and not receipt.get('five') and not receipt['rev']
        for c in r['cards']:
            card=cards[c]
            evidence=card['name']+'。'+card['appearance'].replace('目标图与参考图中','照片中')+'相关鉴别：'+'、'.join(card['candidates'])+'。'
            assert evidence in receipt['prompt']
            uses[c,r['role']]+=1
    assert {k for k,_ in uses}=={f'G{i:02}' for i in range(1,19)} and sum(uses.values())==2901
    usage=[]
    for c in sorted({k for k,_ in uses}):
        counts={r:uses[c,r] for r in 'CDE'}
        usage.append(dict(id=c,rows=sum(counts.values()),**counts))
    write(out/'card_usage.csv',usage)
    oof=table(d/'oof.csv')
    locks=table(OUT/'development_locks.csv')
    dev=table(d/'visual.csv')
    summary=[]
    for r in locks:
        if r['fair']!='1' or r['arm'] not in ('BQ','joint'):
            continue
        f=r['fold']
        held=[v for v in oof if (v['arm'],v['fair'],v['fold'])==(r['arm'],'1',f)]
        n=sum(v['fold']==f and v['role']=='D' for v in dev)
        assert n==80 and len(held)==len({v['id'] for v in held}) in (130,131)
        summary.append(dict(fold=int(f)+1,arm=r['arm'],dev_n=n,dev_fn=int(float(r['fn'])),
                            dev_fp=int(float(r['fp'])),held_n=len(held),
                            held_fn=sum(v['y']=='1' and v['pred']=='0' for v in held),
                            held_fp=sum(v['y']=='0' and v['pred']=='1' for v in held)))
    assert len(summary)==10
    write(out/'fold_errors.csv',summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('single_full',type=Path)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    audit(args.single_full,args.out)
