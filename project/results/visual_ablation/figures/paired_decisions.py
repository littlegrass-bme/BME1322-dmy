"""Reproduce the two paired comparisons without fitting or calling a model.

Inputs: single_full/oof.csv, visual_base/oof.csv, scale_private.json, ddi_metadata.csv.
The output contains aggregate counts only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired(y, before, after):
    right0 = np.asarray(before) == y
    right1 = np.asarray(after) == y
    return dict(n=len(y), correct_before=int(right0.sum()), correct_after=int(right1.sum()),
                fp_fixed=int((~right0 & right1 & ~y).sum()),
                fn_fixed=int((~right0 & right1 & y).sum()),
                fp_added=int((right0 & ~right1 & ~y).sum()),
                fn_added=int((right0 & ~right1 & y).sum()))


def compare(oof, visual, archive, metadata):
    b = pd.read_csv(oof).query("arm == 'B'")
    v = pd.read_csv(visual).query("arm == 'dynamic_narrow_platt'")
    pair = b.merge(v, on=['id', 'fair'], validate='one_to_one', suffixes=('', '_visual'))
    assert len(b) == len(v) == len(pair) == 1302
    for field in ('pred', 'y'):
        assert pair[field].equals(pair[field+'_visual'])
    np.testing.assert_allclose(pair.prob, pair.prob_visual, atol=1e-12, rtol=0)
    off, on = [b[b.fair == flag].set_index('id').sort_index() for flag in (0,1)]
    fixed = ['fold','B','y','p1','p2','cut1','cut2']
    assert len(off) == 651 and off[fixed].equals(on[fixed])
    same = ~off.handoff & ~on.handoff
    fair = paired(off.y[same].to_numpy(bool), off['last'][same], on['last'][same])
    fair.update(handoff_off=int(off.handoff.sum()), handoff_on=int(on.handoff.sum()),
                handoff_both=int((off.handoff & on.handoff).sum()))
    for name, arm in [('off',off),('on',on)]:
        auto = arm[~arm.handoff]
        fair['auto_fn_'+name] = int(((auto.y==1) & (auto['last']==0)).sum())
        fair['auto_fp_'+name] = int(((auto.y==0) & (auto['last']==1)).sum())

    truth = pd.read_csv(metadata).set_index('DDI_ID', verify_integrity=True).malignant
    assert truth.dtype == bool and np.array_equal(truth.loc[off.index],off.y)
    records = json.loads(archive.read_bytes())['rows']
    assert len(records) == 651 and {r['id'] for r in records} == set(off.index)
    exits = []
    for r in records:
        initial = last = r['arms']['chosen_5']
        for step in r['later']['complete']:
            if not last['gray']:
                break
            last = step
        if initial['gray'] and not last['gray']:
            exits.append((truth.at[r['id']], initial['positive'], last['positive']))
    y, first, final = np.array(exits, dtype=bool).T
    return {'visual_faircal_common_auto':fair, 'primary_gray_exits':paired(y, first, final)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('oof','visual','archive','metadata'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)),indent=2))
