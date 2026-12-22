"""Paired OOF classification changes, stratified by fold, skin group and label."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def compare(data):
    rows = []
    for fair in (0, 1):
        def arm(name):
            t = data[(data.arm == name) & (data.fair == fair)].set_index('id', verify_integrity=True)
            assert len(t) == 651 and t.y.sum() == 166
            return t.sort_index()
        ref = arm('BQ')
        for name in ('preset', 'joint'):
            curr = arm(name)
            assert curr[['fold','skin','y','B','Q']].equals(ref[['fold','skin','y','B','Q']])
            for scope in ('initial', 'common_auto'):
                mask = ~(ref.handoff | curr.handoff) if scope == 'common_auto' else np.ones(len(ref), bool)
                col = 'last' if scope == 'common_auto' else 'pred'
                t = ref.loc[mask]
                y = t.y.to_numpy(bool)
                a, b = t[col].to_numpy(bool), curr.loc[mask, col].to_numpy(bool)
                delta = (b == y).astype(int) - (a == y).astype(int)
                rng = np.random.default_rng(42)
                draws = np.zeros(5000, dtype=int)
                for ix in t.groupby(['fold','skin','y']).indices.values():
                    draws += rng.choice(delta[ix], (len(draws), len(ix))).sum(1)
                lo, hi = np.percentile(draws, [2.5,97.5])
                rows.append(dict(fair=fair, reference='BQ', compared=name, scope=scope,
                                 n=len(t), before=int((a == y).sum()), after=int((b == y).sum()),
                                 fixed=int((delta == 1).sum()), harmed=int((delta == -1).sum()),
                                 net=int(delta.sum()), lo=lo, hi=hi,
                                 fn_fixed=int((~a & b & y).sum()), fn_added=int((a & ~b & y).sum()),
                                 fp_fixed=int((a & ~b & ~y).sum()), fp_added=int((~a & b & ~y).sum())))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oof', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    table = compare(pd.read_csv(args.oof))
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))
