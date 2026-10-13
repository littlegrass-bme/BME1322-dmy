"""Fixed-label metrics and reproducible predictive-dependence summaries."""
from __future__ import annotations
import numpy as np

def metrics(y_true, y_pred):
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError('nonempty matching one-dimensional labels required')
    for a in (y,p):
        if a.dtype.kind not in 'iu' or a.dtype.kind=='b' or np.any(a<0) or np.any(a>9):
            raise ValueError('integer labels 0..9 required')
    cm = np.bincount(y.astype(int)*10+p.astype(int),minlength=100).reshape(10,10)
    per = []
    for c in range(10):
        support = int(cm[c].sum()); predicted = int(cm[:,c].sum()); tp=int(cm[c,c])
        precision = tp/predicted if predicted else 0.0
        recall = tp/support if support else None
        f1 = 2*precision*recall/(precision+recall) if support and precision+recall else 0.0
        per.append(dict(label=c,support=support,predicted=predicted,
                        precision=precision if support else None,recall=recall,
                        f1=f1 if support else None))
    observed = [r for r in per if r['support']]
    complete = len(observed)==10
    result = dict(accuracy=float(np.trace(cm)/len(y)),n=len(y),confusion_matrix=cm.tolist(),
                  confusion_orientation='true rows, predicted columns',per_class=per,
                  labels=list(range(10)),complete_class_support=complete,
                  macro_rule='macro is NA if any of labels 0..9 has zero true support; observed_class_macro averages supported labels only')
    for key in ('precision','recall','f1'):
        result['macro_'+key]=float(np.mean([r[key] for r in per])) if complete else None
        result['observed_class_macro_'+key]=float(np.mean([r[key] for r in observed]))
    return result

def grouped_permutation(model, X, y, names, *, seed=2026, repeats=5):
    """Permute a group together without refitting. This is not causal importance."""
    X=np.asarray(X); y=np.asarray(y)
    if X.ndim!=2 or not len(X) or y.ndim!=1 or len(y)!=len(X):
        raise ValueError('X and y must be nonempty aligned feature rows and labels')
    if X.dtype.kind not in 'biuf' or not np.all(np.isfinite(X)):
        raise ValueError('X must contain finite numeric feature states')
    if y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>9):
        raise ValueError('y must contain integer labels 0..9')
    names=tuple(names)
    if X.shape[1]!=len(names) or len(set(names))!=len(names):
        raise ValueError('names must uniquely identify every X column')
    if isinstance(seed,bool) or not isinstance(seed,(int,np.integer)):
        raise ValueError('seed must be an integer')
    if isinstance(repeats,bool) or not isinstance(repeats,(int,np.integer)) or int(repeats)<1:
        raise ValueError('repeats must be a positive integer')
    repeats=int(repeats)
    baseline=float(np.mean(model.predict(X)==y))
    rng=np.random.default_rng(seed)
    results={}
    for group in (('C','E'),('H','J'),('G',),('Q',)):
        if not all(n in names for n in group):
            continue
        columns=[names.index(n) for n in group]
        drops=[]
        for _ in range(repeats):
            order=rng.permutation(len(X)); changed=X.copy()
            changed[:,columns]=X[order][:,columns]
            drops.append(baseline-float(np.mean(model.predict(changed)==y)))
        results['+'.join(group)]=dict(accuracy_drop_mean=float(np.mean(drops)),
                                     accuracy_drop_std=float(np.std(drops)),drops=drops)
    return dict(baseline_accuracy=baseline,seed=int(seed),repeats=repeats,sample_count=len(y),groups=results,
                interpretation='Prediction dependence: joint relations to other groups are disrupted; not causal.')
