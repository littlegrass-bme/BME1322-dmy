"""Rebuild five development grids and verify the selected weights, without test labels.

Usage: python development_grid.py <private experiment directory> <output CSV>
Reads visual.csv, scores.csv and locked.json. No image, network or model access.
"""
from pathlib import Path
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit


def candidates(c, d, w, fc):
    weights = np.c_[1000 - w.sum(1), w] / 1000
    columns = ['B', 'Q', 'V']
    offset = np.zeros((len(w), 3))
    if fc:
        z = logit(weights @ c[columns].values.T)
        neg = c.y.values == 0
        pooled = np.quantile(z[:, neg], .8, axis=1)
        for j, group in enumerate([12, 34, 56]):
            subset = neg & (c.est.values == group)
            if subset.sum() >= 10:
                offset[:, j] = np.quantile(z[:, subset], .8, axis=1) - pooled
    scores = logit(weights @ d[columns].values.T)
    scores -= offset[:, np.searchsorted([12, 34, 56], d.est.values)]
    y = d.y.values.astype(bool)
    # The threshold must be strictly above the first disallowed false positive.
    floor = np.sort(scores[:, ~y], axis=1)[:, ::-1][:, (~y).sum() // 5]
    cut = np.where(scores[:, y] > floor[:, None], scores[:, y], np.inf).min(1)
    pred = scores >= cut[:, None]
    sens = np.stack([pred[:, y & (d.skin.values == group)].mean(1) for group in [12, 34, 56]])
    return pd.DataFrame(dict(q=w[:, 0], v=w[:, 1], fn=(~pred[:, y]).sum(1),
                            worst=sens.min(0), fp=pred[:, ~y].sum(1),
                            loss=(np.logaddexp(0, scores) - scores*y).mean(1)))


def best(t):
    return t.sort_values(['fn','worst','fp','loss','v','q'],
                         ascending=[True,False,True,True,True,True]).iloc[0]


def grid(path, target):
    keys = ['fold', 'role', 'id']
    visual = pd.read_csv(path / 'visual.csv').query("role in ['C','D']")
    scores = pd.read_csv(path / 'scores.csv', usecols=keys+['z']).query("role in ['C','D']")
    dev = visual.merge(scores, on=keys, validate='one_to_one')
    assert len(dev) == len(visual) == len(scores) == 800
    locks = json.loads((path/'locked.json').read_bytes())['locks']
    scan = np.array([(q,v) for q in range(0,1001,10) for v in range(0,1001-q,10)])
    frames = []
    for lock in locks:
        if lock['arm'] != 'joint':
            continue
        fold, fair = lock['fold'], lock['fair']
        t = dev[dev.fold == fold].copy()
        platt = lock['platt']
        t['V'] = expit(t[['z']].values @ platt['weights'] + platt['intercept'])
        c, d = t[t.role == 'C'], t[t.role == 'D']
        assert len(c) == len(d) == 80
        coarse = candidates(c, d, scan, fair)
        point = best(coarse)
        q0, v0 = int(point.q), int(point.v)
        local = np.array([(q,v) for q in range(max(0,q0-10), q0+11)
                          for v in range(max(0,v0-10), v0+11) if q+v<=1000])
        chosen = best(candidates(c, d, local, fair))
        assert all(chosen[k] == lock[k] for k in ['q','v','fn','fp'])
        frames.append(coarse.assign(fair=fair, fold=fold))
    data = pd.concat(frames)
    assert len(data) == 10*5151 and not data.duplicated(['fair','fold','q','v']).any()
    g = data.groupby(['fair','q','v'], as_index=False).agg(fn_mean=('fn','mean'), fp_mean=('fp','mean'))
    g['Q_pct'], g['V_pct'] = g.q//10, g.v//10
    g['B_pct'] = 100 - g.Q_pct - g.V_pct
    g[['fair','B_pct','Q_pct','V_pct','fn_mean','fp_mean']].to_csv(target, index=False)
    print('Verified 10 locks, wrote', len(g), 'points')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('private', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    grid(args.private, args.output)
