"""Train-only development and a separately guarded, single final evaluation.

Run this file by absolute path with the verified Python, even from TEMP.
Generated arrays and local data stay under ignored assignment2/runs/v2.
"""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import secrets
import time
from datetime import datetime, timezone
import numpy as np
from assignment2 import bayes_net
from assignment2.data import mnist as data_pipeline
from assignment2.research_v2 import dataset_roles
from assignment2.research_v2.models import CategoricalNB,SmallBN
from assignment2.research_v2.evaluation import metrics,grouped_permutation

SEED=2026
RUNS=ROOT/'assignment2/runs/v2'
INNER_VALIDATION_SIZE=10_000
ROWS={'N0':tuple(range(10)),'N1':tuple(range(10)),
      'N1+G':tuple(range(11)),'N1+Q':tuple(range(10))+(11,),
      'N1+G+Q':tuple(range(12))}
NAMES=bayes_net.FEATURE_NAMES+('G','Q')
CARDS=bayes_net.FEATURE_CARDINALITIES+(5,5)
ARCHITECTURES=('NB','BN')
PROTOCOLS=('teacher-only','teacher+history')
MODEL_KEYS=tuple(f'{row}__{architecture}' for row in ROWS for architecture in ARCHITECTURES)

def digest(a): return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def json_hash(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+'\n'
    with path.open('x',encoding='utf-8',newline='') as stream:
        stream.write(payload)
def source_hashes():
    # Match the frozen read-only artifact validator: every registered V2
    # module is part of the source snapshot, including the frozen analysis code.
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob('*.py'))}

def frozen_source_hashes():
    paths=(ROOT/'assignment2/bayes_net.py',ROOT/'assignment2/data/mnist.py')
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def transform_config_hash():
    from assignment2.research_v2.preprocessing import DEFAULT_TRANSFORM_CONFIG
    return DEFAULT_TRANSFORM_CONFIG.config_hash

def geometry_config_hash():
    return json_hash({'registered_cuts':[0.20,0.35],
                      'features_source_sha256':source_hashes()['features.py']})

def new_run_directory(prefix):
    if not re.fullmatch(r'[a-z][a-z0-9-]{0,31}',prefix):
        raise ValueError('run prefix must be a short lowercase identifier')
    RUNS.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    while True:
        run_id=f'{prefix}-{stamp}-{secrets.token_hex(4)}'
        destination=RUNS/run_id
        try:
            destination.mkdir()
        except FileExistsError:
            continue
        return run_id,destination

def resolve_run_directory(run_id):
    if not isinstance(run_id,str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,31}-\d{8}T\d{6}Z-[0-9a-f]{8}',run_id):
        raise ValueError('run_id must be a generated unique V2 run identifier')
    destination=(RUNS/run_id).resolve()
    if destination.parent!=RUNS.resolve():
        raise ValueError('run_id escaped the V2 run root')
    return destination

def six_folds(labels,seed=SEED):
    y=np.asarray(labels)
    if y.ndim!=1 or len(y)%6 or y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>9):
        raise ValueError('integer 0..9 labels with size divisible by six required')
    rng=np.random.default_rng(seed)
    counts=np.bincount(y,minlength=10); quota=np.tile((counts//6)[:,None],(1,6))
    sizes=quota.sum(axis=0)
    for c in range(10):
        order=sorted(range(6),key=lambda f:(int(sizes[f]),f))
        for f in order[:int(counts[c]%6)]: quota[c,f]+=1; sizes[f]+=1
    if not np.all(sizes==len(y)//6): raise ValueError('failed balanced quotas')
    folds=[[] for _ in range(6)]
    for c in range(10):
        indices=rng.permutation(np.flatnonzero(y==c)); offset=0
        for f in range(6):
            n=int(quota[c,f]); folds[f].extend(indices[offset:offset+n]); offset+=n
    return [rng.permutation(np.array(f,dtype=np.int64)) for f in folds]

def split_metadata(y,folds):
    return dict(seed=SEED,kind='six mutually exclusive stratified folds, not writer-disjoint',
                folds=[dict(fold=i,n=len(f),indices_sha256=digest(f),
                            supports=np.bincount(y[f],minlength=10).tolist()) for i,f in enumerate(folds)])

def inner_indices(labels,training_indices,seed=SEED):
    train=np.asarray(training_indices,dtype=np.int64)
    if train.ndim!=1 or len(train)<2: raise ValueError('at least two outer-training indices are required')
    size=min(INNER_VALIDATION_SIZE,max(1,len(train)//5))
    a,b,_=data_pipeline.stratified_split_indices(labels[train],validation_size=size,seed=seed)
    return train[a],train[b]

def make_model(architecture,columns):
    if architecture not in ('NB','BN'): raise ValueError('architecture must be NB or BN')
    kwargs=dict(feature_names=tuple(NAMES[c] for c in columns),
                cardinalities=tuple(CARDS[c] for c in columns))
    return (CategoricalNB if architecture=='NB' else SmallBN)(**kwargs)

def row_matrix(arrays,row,cut):
    key='N0' if row=='N0' else str(cut)
    return arrays[key][:,ROWS[row]]

def select_cut(arrays,y,training_indices):
    train,valid=inner_indices(y,training_indices)
    scores={}
    for cut in (.20,.35):
        X=row_matrix(arrays,'N1+G+Q',cut); values=[]
        for architecture in ('NB','BN'):
            model=make_model(architecture,ROWS['N1+G+Q']).fit(X[train],y[train])
            values.append(model.score(X[valid],y[valid]))
        scores[str(cut)]=dict(nb_accuracy=values[0],bn_accuracy=values[1],mean_accuracy=float(np.mean(values)))
    chosen=max((.20,.35),key=lambda c:(scores[str(c)]['mean_accuracy'],-c))
    return chosen,dict(chosen=chosen,scores=scores,train_indices_sha256=digest(train),
                       validation_indices_sha256=digest(valid),fit_n=len(train),validation_n=len(valid),
                       rule='mean inner NB/BN G+Q accuracy; tie .20; same cut for all G rows')

def load_train():
    """Load only canonical official train IDX files; development never opens test."""
    X,y=dataset_roles.load_mnist_training_data()
    data_hashes={
        'images_sha256':hashlib.sha256(np.ascontiguousarray(X,dtype=np.uint8).tobytes()).hexdigest(),
        'labels_sha256':hashlib.sha256(np.ascontiguousarray(y,dtype='<i8').tobytes()).hexdigest(),
    }
    return X,y,data_hashes

def extract_arrays(X,destination):
    from assignment2.research_v2.preprocessing import transform_images
    from assignment2.research_v2.features import extract_features,GeometryConfig
    X=np.asarray(X)
    if X.ndim!=2 or X.shape[1]!=784 or X.dtype.kind not in 'iu' or np.any(X<0) or np.any(X>255):
        raise ValueError('raw images must be integer (n,784) grayscale pixels')
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    X=X.astype(np.uint8,copy=False)
    started=time.perf_counter(); old=bayes_net.extract_legacy_features(X)
    timing={'N0_extraction_seconds':time.perf_counter()-started}
    normalized=[]; transform_diag=[]; started=time.perf_counter()
    for start in range(0,len(X),256):
        pixels,diag=transform_images(X[start:start+256]); normalized.append(pixels); transform_diag.extend(diag)
        if start%5120==0: print('normalize',start,'/',len(X),flush=True)
    Z=np.concatenate(normalized) if normalized else np.empty((0,784),dtype=np.uint8)
    timing['normalization_seconds']=time.perf_counter()-started
    arrays={'N0':old}; validity={}
    for cut in (.20,.35):
        batches=[]; all_diag=[]; started=time.perf_counter()
        for start in range(0,len(Z),256):
            F,diag=extract_features(Z[start:start+256],GeometryConfig(cap_ratio_cut=cut),return_diagnostics=True)
            batches.append(F); all_diag.extend(diag)
            if start%5120==0: print('features',cut,start,'/',len(Z),flush=True)
        arrays[str(cut)]=np.concatenate(batches) if batches else np.empty((0,12),dtype=np.uint8)
        timing['features_'+str(cut)+'_seconds']=time.perf_counter()-started
        validity[str(cut)]={name:dict(
            valid=int(np.count_nonzero(arrays[str(cut)][:,c])),
            unmeasurable=int(np.count_nonzero(arrays[str(cut)][:,c]==0)),
            valid_rate=float(np.mean(arrays[str(cut)][:,c]!=0)),
            unmeasurable_rate=float(np.mean(arrays[str(cut)][:,c]==0)))
            for name,c in (('G',10),('Q',11))}
        # No labels are supplied to extraction. Detailed evidence stays local.
        with (destination/('geometry_'+str(cut)+'.jsonl')).open('w',encoding='utf-8') as stream:
            for record in all_diag: stream.write(json.dumps(record,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else float(a))+'\n')
    with (destination/'transform.jsonl').open('w',encoding='utf-8') as stream:
        for record in transform_diag: stream.write(json.dumps(record,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else float(a))+'\n')
    np.savez_compressed(destination/'features.npz',**arrays)
    write_json(destination/'extraction.json',dict(timing=timing,validity=validity,batch_size=256,n=len(X),
                                                machine=platform.platform(),processor=platform.processor()))
    return arrays,timing,validity

def development(smoke=False,run_id=None):
    """Run train-only six-fold development in a fresh, unique artifact directory."""
    if run_id is None:
        run_id,destination=new_run_directory('teacher-smoke' if smoke else 'teacher-dev')
    else:
        destination=resolve_run_directory(run_id)
        destination.mkdir(parents=True,exist_ok=False)
    starting_sources=source_hashes(); starting_frozen=frozen_source_hashes()
    X,y,data_hashes=load_train()
    if not smoke and (len(y)!=60_000 or X.shape!=(60_000,784)):
        raise ValueError('formal development requires the complete 60,000-row official training set')
    if smoke:
        # Train-only smoke fixture: at most 60 rows per class, never a test read.
        idx=np.concatenate([np.flatnonzero(y==c)[:60] for c in range(10) if np.any(y==c)])
        X=X[idx]; y=y[idx]
        if len(y)<60 or len(np.unique(y))<2: raise ValueError('smoke requires at least two represented classes')
    data_dir=destination/'data'
    arrays,timing,validity=extract_arrays(X,data_dir)
    extraction_summary=data_dir/'extraction.json'
    (destination/'extraction.json').write_bytes(extraction_summary.read_bytes())
    folds=six_folds(y); write_json(destination/'split.json',split_metadata(y,folds))
    np.savez_compressed(destination/'split.npz',**{str(i):f for i,f in enumerate(folds)})
    all_indices=np.arange(len(y)); results=[]; selections=[]
    for fold,validation in enumerate(folds):
        training=np.setdiff1d(all_indices,validation)
        cut,selection=select_cut(arrays,y,training); selection['fold']=fold; selections.append(selection)
        for row in ROWS:
            F=row_matrix(arrays,row,cut)
            for architecture in ('NB','BN'):
                started=time.perf_counter(); model=make_model(architecture,ROWS[row]).fit(F[training],y[training]); fit=time.perf_counter()-started
                started=time.perf_counter(); pred=model.predict(F[validation]); predict=time.perf_counter()-started
                stem=f'fold-{fold}_{row}_{architecture}'
                pred_path=destination/(stem+'.npz')
                np.savez_compressed(pred_path,y_true=y[validation],y_pred=pred,indices=validation)
                entry=dict(fold=fold,row=row,architecture=architecture,cut=cut,domain='teacher',role='outer development validation',
                           fit_n=len(training),validation_n=len(validation),metrics=metrics(y[validation],pred),
                           fit_seconds=fit,predict_seconds=predict,extraction_seconds=float(sum(timing.values())),
                           train_indices_sha256=digest(training),validation_indices_sha256=digest(validation),
                           predictions=stem+'.npz',predictions_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest())
                if row=='N1+G+Q':
                    entry['permutation']=grouped_permutation(
                        model,F[validation],y[validation],list(NAMES),seed=2026,repeats=5)
                    entry['permutation']['validation_indices_sha256']=digest(validation)
                    if set(entry['permutation']['groups'])!={'C+E','H+J','G','Q'}:
                        raise RuntimeError('G+Q permutation output is missing a preregistered group')
                    if not np.isclose(entry['permutation']['baseline_accuracy'],entry['metrics']['accuracy']):
                        raise RuntimeError('permutation baseline differs from outer validation accuracy')
                results.append(entry)
                print('outer',fold,row,architecture,entry['metrics']['accuracy'],flush=True)
    if starting_sources!=source_hashes() or starting_frozen!=frozen_source_hashes():
        raise RuntimeError('source changed during run; do not report as a coherent execution')
    config=dict(run_id=run_id,seed=SEED,alpha=1,rows={k:list(v) for k,v in ROWS.items()},
                data_protocol='teacher-only',outer_folds=6,outer_validation_n=len(y)//6,
                optional_gq=False,optional_hstar=False,selection_rule='mean inner NB/BN G+Q accuracy; tie .20',
                source_sha256=starting_sources,data_sha256=data_hashes,
                frozen_source_sha256=starting_frozen,transform_config_sha256=transform_config_hash(),
                geometry_config_sha256=geometry_config_hash(),
                training_data_source='official MNIST train IDX only',training_data_n=int(len(y)),
                protocol_sha256=hashlib.sha256((Path(__file__).parent/'protocol.md').read_bytes()).hexdigest())
    config['config_sha256']=json_hash(config)
    write_json(destination/'config.json',config)
    write_json(destination/'results.json',dict(config=config,selections=selections,results=results,
                                              timing=timing,validity=validity,smoke=smoke,
                                              source_sha256=starting_sources,data_sha256=data_hashes))
    return destination

def _save_model_archive(arrays,y,cut,destination):
    saved={}; manifest={}
    for row,columns in ROWS.items():
        F=row_matrix(arrays,row,cut)
        for architecture in ('NB','BN'):
            started=time.perf_counter()
            model=make_model(architecture,columns).fit(F,y)
            fit_seconds=time.perf_counter()-started
            stem=f'{row}__{architecture}'
            manifest[stem]=dict(row=row,architecture=architecture,columns=list(columns),
                                feature_names=list(model.feature_names_),
                                cardinalities=list(model.feature_cardinalities_),alpha=1,
                                fit_seconds=fit_seconds)
            saved[stem+'__class_count']=model.class_count_
            saved[stem+'__class_log_prior']=model.class_log_prior_
            for i,(counts,contexts,log_probs) in enumerate(zip(
                model.cpt_counts_,model.context_counts_,model.cpt_log_probabilities_)):
                saved[f'{stem}__counts_{i}']=counts
                saved[f'{stem}__contexts_{i}']=contexts
                saved[f'{stem}__log_probs_{i}']=log_probs
    destination=Path(destination)
    if destination.exists(): raise FileExistsError(destination)
    np.savez_compressed(destination,**saved)
    return manifest,hashlib.sha256(destination.read_bytes()).hexdigest()

def load_locked_models(run_id):
    """Restore the final NB/BN objects from numeric-only, non-pickle artifacts."""
    destination=resolve_run_directory(run_id)
    lock=json.loads((destination/'final_lock.json').read_text(encoding='utf-8'))
    archive=destination/'final_models.npz'
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=lock['final_models_sha256']:
        raise ValueError('locked model archive hash mismatch')
    models={}
    with np.load(archive,allow_pickle=False) as saved:
        for stem,spec in lock['models'].items():
            model=make_model(spec['architecture'],spec['columns'])
            model.class_count_=saved[stem+'__class_count'].copy()
            model.class_log_prior_=saved[stem+'__class_log_prior'].copy()
            model.class_prior_=np.exp(model.class_log_prior_)
            model.cpt_counts_=tuple(saved[f'{stem}__counts_{i}'].copy() for i in range(len(spec['columns'])))
            model.context_counts_=tuple(saved[f'{stem}__contexts_{i}'].copy() for i in range(len(spec['columns'])))
            model.cpt_log_probabilities_=tuple(saved[f'{stem}__log_probs_{i}'].copy() for i in range(len(spec['columns'])))
            model.cpt_probabilities_=tuple(np.exp(value) for value in model.cpt_log_probabilities_)
            model.n_features_in_=len(spec['columns']); model._is_fitted=True
            models[stem]=model
    return models

def freeze_final(run_id):
    destination=resolve_run_directory(run_id)
    if not destination.is_dir(): raise FileNotFoundError(destination)
    starting_sources=source_hashes(); starting_frozen=frozen_source_hashes()
    development_dir=destination
    dev=json.loads((development_dir/'results.json').read_text(encoding='utf-8'))
    if dev.get('smoke') or dev['config'].get('outer_validation_n')!=10_000:
        raise ValueError('final selection requires completed, full-size six-fold teacher development')
    if dev['config']['source_sha256']!=starting_sources: raise RuntimeError('source changed since development')
    if dev['config'].get('frozen_source_sha256')!=starting_frozen: raise RuntimeError('frozen course source changed since development')
    with np.load(development_dir/'data'/'features.npz',allow_pickle=False) as archive:
        arrays={name:archive[name].copy() for name in archive.files}
    _,y,data_hashes=load_train()
    if len(y)!=60_000 or dev['config']['data_sha256']!=data_hashes:
        raise RuntimeError('training data differs from completed development run')
    cut,selection=select_cut(arrays,y,np.arange(len(y)))
    models,models_sha256=_save_model_archive(arrays,y,cut,destination/'final_models.npz')
    if starting_sources!=source_hashes() or starting_frozen!=frozen_source_hashes():
        raise RuntimeError('source changed during final lock build; do not report a coherent lock')
    config=dict(run_id=run_id,seed=SEED,alpha=1,cut=cut,selection=selection,rows={k:list(v) for k,v in ROWS.items()},
                source_sha256=source_hashes(),frozen_source_sha256=frozen_source_hashes(),
                transform_config_sha256=transform_config_hash(),geometry_config_sha256=geometry_config_hash(),
                data_sha256=data_hashes,data_protocol='teacher-only',
                optional_gq=False,optional_hstar=False,
                prior_official_test_use='frozen v1 already used official test; not historically unseen blind data',
                development_config_sha256=dev['config']['config_sha256'],
                final_train_n=60_000,final_inner_train_n=50_000,final_inner_validation_n=10_000,
                models=models,final_models_sha256=models_sha256,
                protocol_sha256=hashlib.sha256((Path(__file__).parent/'protocol.md').read_bytes()).hexdigest())
    config['config_sha256']=json_hash(config)
    lock_path=destination/'final_lock.json'
    write_json(lock_path,config)
    lock_hash=hashlib.sha256(lock_path.read_bytes()).hexdigest()
    print('final configuration locked',config['config_sha256'],'lock_sha256',lock_hash,flush=True)
    return config

def _prior_final_test_artifacts():
    if not RUNS.exists(): return []
    found=[]
    for path in RUNS.rglob('*'):
        if path.name in ('official_test_evaluation.claim','official_test_results.json','results.json') and (
            path.name!='results.json' or path.parent.name=='official_test'
        ):
            found.append(path)
    return found

def final_evaluation(run_id,approved_lock_sha256):
    """Run once only after the coordinator has reviewed and supplied the lock hash."""
    destination=resolve_run_directory(run_id)
    lock_path=destination/'final_lock.json'
    lock_bytes=lock_path.read_bytes()
    actual_lock_sha256=hashlib.sha256(lock_bytes).hexdigest()
    if actual_lock_sha256!=approved_lock_sha256:
        raise ValueError('approved lock hash does not match this run')
    config=json.loads(lock_bytes.decode('utf-8'))
    if config['source_sha256']!=source_hashes() or config.get('frozen_source_sha256')!=frozen_source_hashes():
        raise RuntimeError('source changed since final lock')
    existing=_prior_final_test_artifacts()
    if existing: raise RuntimeError('an official-test claim/result already exists; never repeat evaluation')
    test_dir=destination/'official_test'
    if test_dir.exists(): raise RuntimeError('official-test artifact directory already exists')
    # Create a durable exclusive claim before the test loader is called.
    claim=destination/'official_test_evaluation.claim'
    fd=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w',encoding='utf-8') as stream:
        stream.write(json.dumps({'claimed_utc':datetime.now(timezone.utc).isoformat(),
                                 'run_id':run_id,'approved_lock_sha256':approved_lock_sha256})+'\n')
    test=data_pipeline.load_official_test()
    test_dir.mkdir()
    arrays,timing,validity=extract_arrays(test.X_test,test_dir/'data')
    (test_dir/'extraction.json').write_bytes((test_dir/'data'/'extraction.json').read_bytes())
    models=load_locked_models(run_id); results=[]
    for row in ROWS:
        validation=row_matrix(arrays,row,config['cut'])
        for architecture in ('NB','BN'):
            stem=f'{row}__{architecture}'; model=models[stem]
            started=time.perf_counter(); pred=model.predict(validation); predict=time.perf_counter()-started
            pred_path=test_dir/(stem+'.npz')
            np.savez_compressed(pred_path,y_true=test.y_test,y_pred=pred)
            results.append(dict(row=row,architecture=architecture,domain='teacher',role='locked official final',
                                fit_n=60_000,validation_n=len(test.y_test),
                                fit_seconds=float(config['models'][stem]['fit_seconds']),
                                predict_seconds=predict,metrics=metrics(test.y_test,pred),
                                predictions=pred_path.name,
                                predictions_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest()))
            print('locked final',row,architecture,results[-1]['metrics']['accuracy'],flush=True)
    write_json(test_dir/'results.json',dict(config=config,results=results,timing=timing,validity=validity,
        lock_sha256=actual_lock_sha256,
        test_metadata=test.metadata))
    return test_dir/'results.json'

def fit_with_role_filter(model,teacher_X,teacher_y,manifest,cutoff,*,data_protocol,current_batch=None,allowed_batches=None,feature_fn=None):
    """Fit teacher arrays plus only globally role-filtered manual records.

    UI adapters should call this instead of reading a CSV and concatenating
    every saved user image.  Filtering and cross-manifest hash checks happen
    before any image is decoded.
    """
    from assignment2.research_v2.dataset_roles import load_training_manifests
    if data_protocol not in ('teacher-only','teacher+history'):
        raise ValueError('data_protocol must explicitly be teacher-only or teacher+history')
    teacher_X=np.asarray(teacher_X); teacher_y=np.asarray(teacher_y)
    if teacher_X.ndim!=2 or teacher_y.ndim!=1 or len(teacher_X)!=len(teacher_y):
        raise ValueError('teacher arrays must be aligned matrices/vectors')
    if data_protocol=='teacher-only':
        model.fit(teacher_X,teacher_y)
        return model,()
    if current_batch in ('B1','B2','B3','B4'):
        order=('B1','B2','B3','B4')
        current_index=order.index(current_batch)
        historical={'B0'}|set(order[:current_index])
        allowed_batches=historical if allowed_batches is None else historical & set(allowed_batches)
    X,y,records=load_training_manifests(
        manifest,cutoff=cutoff,current_batch=current_batch,allowed_batches=allowed_batches)
    if len(X):
        if feature_fn is None: raise ValueError('manual feature transform required')
        manual_features=np.asarray(feature_fn(X))
        if manual_features.ndim!=2 or len(manual_features)!=len(y) or manual_features.shape[1]!=teacher_X.shape[1]:
            raise ValueError('manual feature transform must match the teacher feature matrix')
        teacher_X=np.concatenate((teacher_X,manual_features))
        teacher_y=np.concatenate((teacher_y,y))
    model.fit(teacher_X,teacher_y)
    return model,records

def initialize_b0_manifest(manual_directory=None):
    """Explicit historical-pool migration; never alters old CSV or images.

    CSV records contain user truth and image hashes, but cannot prove training
    history. Unknown session, fitted model and prediction times stay unknown.
    """
    from assignment2.research_v2.dataset_roles import import_legacy_manual_csv,read_role_manifest
    directory=Path(manual_directory) if manual_directory is not None else ROOT/'assignment2/manual'
    directory=directory.resolve(); csv_path=directory/'labels.csv'
    destination=directory/'roles_v2.json'; provenance_path=directory/'v2_provenance.json'
    if destination.exists() or provenance_path.exists():
        if destination.exists() and provenance_path.exists(): return destination
        raise RuntimeError('partial B0 snapshot exists; refusing rescan or overwrite')
    # Read only hashes for the explicit one-time role assignment.  The importer
    # performs the local label/image-path validation without exposing rows.
    with csv_path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames is None or set(reader.fieldnames)!={'sample_id','image_path','label','created_utc'}:
            raise ValueError('legacy labels CSV schema does not match the manual-data contract')
        role_by_hash={}
        for row in reader:
            sample_hash=row.get('sample_id')
            if not sample_hash or sample_hash in role_by_hash: raise ValueError('missing or duplicate sample hash in B0 snapshot')
            role_by_hash[sample_hash]='train'
    import_legacy_manual_csv(csv_path,destination,role_by_sample_hash=role_by_hash,batch_id='B0')
    _,records=read_role_manifest(destination)
    sample_hashes=sorted(record.sample_hash for record in records)
    sample_hash_set_sha256=hashlib.sha256(('\n'.join(sample_hashes)+'\n').encode('ascii')).hexdigest()
    csv_stat=csv_path.stat()
    write_json(provenance_path,dict(role='historical pool B0',count=len(records),
        sample_hash_set_sha256=sample_hash_set_sha256,
        source_csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        source_snapshot_time_utc=datetime.now(timezone.utc).isoformat(),
        filesystem_timestamp_utc=datetime.fromtimestamp(csv_stat.st_mtime,timezone.utc).isoformat(),
        filesystem_timestamp_source='labels.csv filesystem mtime; snapshot provenance only, not sample creation/training time',
        session_id='unknown',training_history='User reports no active retraining; training history missing',
        image_transform='legacy UI already stored 28x28; exact original transform unknown; never reprocessed during import',
        source_csv_edited=False,images_opened_during_import=False))
    return destination

class ManualRolling:
    """Local two-protocol, ten-model predict → score → safe promotion flow."""
    def __init__(self,directory,*,historical_hashes=()):
        self.directory=Path(directory).resolve()
        self.directory.mkdir(parents=True,exist_ok=True)
        self.historical_hashes=set(historical_hashes)

    def _status_path(self,batch_id,state): return self.directory/f'{batch_id}.{state}.json'

    @staticmethod
    def _aware_utc(value,field):
        try:
            parsed=value if isinstance(value,datetime) else datetime.fromisoformat(value.replace('Z','+00:00'))
        except (AttributeError,TypeError,ValueError) as exc:
            raise ValueError(f'{field} must be an ISO timestamp with UTC timezone') from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None or parsed.utcoffset().total_seconds()!=0:
            raise ValueError(f'{field} must be timezone-aware UTC')
        return parsed.astimezone(timezone.utc)

    def _prior_states(self):
        from assignment2.research_v2.dataset_roles import read_role_manifest
        states={}
        for batch in ('B1','B2','B3'):
            path=self._status_path(batch,'promoted')
            if path.exists():
                value=json.loads(path.read_text(encoding='utf-8'))
                predicted_path=self._status_path(batch,'predicted')
                scored_path=self._status_path(batch,'scored')
                if (value.get('batch_id')!=batch or value.get('status')!='promoted'
                    or not predicted_path.is_file() or not scored_path.is_file()):
                    raise ValueError('prior promotion status is corrupt')
                predicted=json.loads(predicted_path.read_text(encoding='utf-8'))
                scored=json.loads(scored_path.read_text(encoding='utf-8'))
                if (predicted.get('status')!='predicted' or scored.get('status')!='scored'
                    or predicted.get('batch_id')!=batch or scored.get('batch_id')!=batch
                    or scored.get('label_source')!='user'
                    or set(scored.get('scores',{}))!={self._prediction_key(p,m) for p in PROTOCOLS for m in MODEL_KEYS}
                    or set(value.get('promoted_manifests',{}))!=set(PROTOCOLS)
                    or set(value.get('promoted_manifest_sha256',{}))!=set(PROTOCOLS)):
                    raise ValueError('prior batch lifecycle evidence is incomplete or forged')
                promoted_hashes=[]
                for protocol in PROTOCOLS:
                    name=value['promoted_manifests'][protocol]
                    manifest_path=self.directory/name
                    if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=value['promoted_manifest_sha256'][protocol]:
                        raise ValueError('prior promoted role manifest changed')
                    _,records=read_role_manifest(manifest_path)
                    if (not records or any(record.batch_id!=batch or record.role!='train'
                        or record.batch_state!='promoted' or record.label_source!='user' or record.label is None
                        for record in records)):
                        raise ValueError('prior promoted manifest is not valid user-scored train data')
                    promoted_hashes.append(tuple(record.sample_hash for record in records))
                if len(set(promoted_hashes))!=1 or list(promoted_hashes[0])!=value.get('sample_hashes'):
                    raise ValueError('prior promoted manifests have inconsistent sample hashes')
                states[batch]='promoted'
        return states

    @staticmethod
    def _protocol_name(protocol):
        return 'teacher-history' if protocol=='teacher+history' else protocol

    @staticmethod
    def _prediction_key(protocol,model_key): return f'{protocol}__{model_key}'

    @staticmethod
    def _manual_matrices(X,cut):
        from assignment2.research_v2.preprocessing import transform_images
        from assignment2.research_v2.features import extract_features,GeometryConfig
        if cut not in (0.20,0.35): raise ValueError('shared manual feature cut must be exactly 0.20 or 0.35')
        n0=bayes_net.extract_legacy_features(X)
        normalized,_=transform_images(X)
        normalized_features=extract_features(normalized,GeometryConfig(cap_ratio_cut=cut))
        return {
            'N0':np.asarray(n0)[:,ROWS['N0']],
            'N1':normalized_features[:,ROWS['N1']],
            'N1+G':normalized_features[:,ROWS['N1+G']],
            'N1+Q':normalized_features[:,ROWS['N1+Q']],
            'N1+G+Q':normalized_features[:,ROWS['N1+G+Q']],
        }

    def predict_batch(self,batch_id,X,sample_hashes,models,versions,cutoffs,*,cut=0.20,session_id,
                      transform_version,created_utc,final_selection_locked=False):
        from PIL import Image
        from assignment2.research_v2.dataset_roles import SampleRecord,archive_batch_predictions,write_role_manifest
        if batch_id not in ('B1','B2','B3','B4'): raise ValueError('real future B1..B4 required')
        if not session_id or not transform_version: raise ValueError('true session and transform version required')
        if set(models)!=set(PROTOCOLS) or set(versions)!=set(PROTOCOLS) or set(cutoffs)!=set(PROTOCOLS):
            raise ValueError('both teacher-only and teacher+history ten-model bundles are required')
        if isinstance(cut,bool) or cut not in (0.20,0.35): raise ValueError('one shared registered cut is required')
        X=np.asarray(X)
        if X.ndim!=2 or X.shape[1]!=784 or X.dtype!=np.uint8 or len(X)!=len(sample_hashes) or not len(X):
            raise ValueError('nonempty uint8 (n,784) images and matching sample hashes required')
        sample_hashes=tuple(sample_hashes)
        if len(set(sample_hashes))!=len(sample_hashes): raise ValueError('duplicate images must remain in one grouped role')
        if any(not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value) for value in sample_hashes):
            raise ValueError('sample hashes must be lowercase SHA-256 digests')
        actual=[hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X]
        if actual!=list(sample_hashes): raise ValueError('sample hashes mismatch')
        known=set(self.historical_hashes)
        for prior in self.directory.glob('B[1-4].predicted.json'):
            known.update(json.loads(prior.read_text(encoding='utf-8'))['sample_hashes'])
        if known & set(sample_hashes): raise ValueError('known exact duplicates cannot become future held-out samples')
        if any(self._status_path(batch_id,state).exists() for state in ('predicted','scored','promoted')):
            raise ValueError('batch already entered the lifecycle; no rescore/reselection')
        created=self._aware_utc(created_utc,'created_utc'); now=datetime.now(timezone.utc)
        if created>now: raise ValueError('batch creation cannot be in the future')
        cutoff_times={}
        for protocol in PROTOCOLS:
            if not isinstance(versions[protocol],str) or not versions[protocol].strip():
                raise ValueError('model version required for each protocol')
            cutoff=self._aware_utc(cutoffs[protocol],'train_cutoff')
            if cutoff>=created: raise ValueError('model train cutoff must precede current batch creation')
            if set(models[protocol])!=set(MODEL_KEYS):
                raise ValueError(f'{protocol} requires all five rows × two architectures')
            cutoff_times[protocol]=cutoff
        prior_states=self._prior_states(); order=('B1','B2','B3','B4')
        for earlier in order[:order.index(batch_id)]:
            if earlier!='B4' and prior_states.get(earlier)!='promoted':
                raise ValueError('earlier development batches must be scored and promoted')
            if earlier!='B4':
                earlier_record=json.loads(self._status_path(earlier,'predicted').read_text(encoding='utf-8'))
                if self._aware_utc(earlier_record.get('created_utc'),'prior created_utc')>=created:
                    raise ValueError('batch creation timestamps must follow strict B1-B4 order')
        if batch_id=='B4' and not final_selection_locked:
            raise ValueError('B4 prediction requires locked final selection')
        matrices=self._manual_matrices(X,cut); predictions={}; expected_names={}
        for protocol in PROTOCOLS:
            for model_key in MODEL_KEYS:
                row,architecture=model_key.rsplit('__',1); model=models[protocol][model_key]
                expected=tuple(NAMES[index] for index in ROWS[row])
                if tuple(getattr(model,'feature_names_',()))!=expected:
                    raise ValueError(f'{protocol}/{model_key} feature schema does not match the frozen row')
                values=np.asarray(model.predict(matrices[row]))
                if values.shape!=(len(X),) or values.dtype.kind not in 'iu' or np.any(values<0) or np.any(values>9):
                    raise ValueError(f'invalid predictions from {protocol}/{model_key}')
                key=self._prediction_key(protocol,model_key); predictions[key]=values
                expected_names[key]=(protocol,row,architecture)
        predicted_at=datetime.now(timezone.utc); predicted_utc=predicted_at.isoformat().replace('+00:00','Z')
        if predicted_at<created: raise ValueError('prediction cannot precede batch creation')
        role='locked-final' if batch_id=='B4' else 'validation'
        image_dir=self.directory/'images'; image_dir.mkdir(exist_ok=True)
        for image,sample_hash in zip(X,sample_hashes):
            image_path=image_dir/(sample_hash+'.png')
            if image_path.exists(): raise ValueError('image archive path already exists')
            Image.fromarray(image.reshape(28,28),mode='L').save(image_path)
        pred_path=self.directory/f'{batch_id}_predictions.npz'
        with pred_path.open('xb') as stream: np.savez_compressed(stream,**predictions)
        manifest_names={}; versions_by_key={}
        for key,(protocol,row,architecture) in expected_names.items():
            pending=tuple(SampleRecord(sample_hash=sample_hash,image_path='images/'+sample_hash+'.png',
                created_utc=created.isoformat().replace('+00:00','Z'),batch_id=batch_id,session_id=session_id,
                role=role,transform_version=transform_version,label_source=None,label=None,
                model_version=None,train_cutoff=None,predicted_utc=None,reviewed_utc=None,
                prediction=None,batch_state='pending_prediction') for sample_hash in sample_hashes)
            model_version=f'{versions[protocol]}|{row}|{architecture}|cut={cut:.2f}'
            archived=archive_batch_predictions(pending,predictions[key],model_version=model_version,
                train_cutoff=cutoff_times[protocol],predicted_utc=predicted_at,
                prior_batch_states=prior_states,final_selection_locked=final_selection_locked)
            name=f'{batch_id}_{self._protocol_name(protocol)}_{row}_{architecture}_predicted.json'
            write_role_manifest(self.directory/name,archived,image_root='.')
            manifest_names[key]=name; versions_by_key[key]=model_version
        manifest_hashes={key:hashlib.sha256((self.directory/name).read_bytes()).hexdigest()
                         for key,name in manifest_names.items()}
        record=dict(batch_id=batch_id,status='predicted',session_id=session_id,role=role,
                    sample_hashes=list(sample_hashes),created_utc=created.isoformat().replace('+00:00','Z'),
                    transform_version=transform_version,shared_cut=cut,model_versions=versions_by_key,
                    protocol_versions=dict(versions),
                    train_cutoffs={protocol:value.isoformat().replace('+00:00','Z') for protocol,value in cutoff_times.items()},
                    predicted_utc=predicted_utc,prediction_archive=pred_path.name,
                    predictions_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest(),
                    prediction_manifests=manifest_names,prediction_manifest_sha256=manifest_hashes,label_source=None)
        write_json(self._status_path(batch_id,'predicted'),record)
        return record

    def score_batch(self,batch_id,true_labels,*,label_source='user'):
        from assignment2.research_v2.dataset_roles import read_role_manifest,score_batch_predictions,write_role_manifest
        if label_source!='user': raise ValueError('predicted labels cannot replace user truth')
        status_path=self._status_path(batch_id,'predicted')
        if not status_path.exists() or self._status_path(batch_id,'scored').exists():
            raise ValueError('score requires archived predictions and no previous score')
        record=json.loads(status_path.read_text(encoding='utf-8')); expected_keys={self._prediction_key(p,m) for p in PROTOCOLS for m in MODEL_KEYS}
        if set(record.get('prediction_manifests',{}))!=expected_keys or set(record.get('prediction_manifest_sha256',{}))!=expected_keys:
            raise ValueError('all twenty protocol/row/architecture prediction manifests are required')
        if any((self.directory/f'{batch_id}_{self._protocol_name(p)}_{row}_{arch}_scored.json').exists()
               for p in PROTOCOLS for row in ROWS for arch in ARCHITECTURES):
            raise ValueError('partial score artifacts exist; refusing overwrite or resume')
        pred_path=self.directory/record['prediction_archive']
        if hashlib.sha256(pred_path.read_bytes()).hexdigest()!=record['predictions_sha256']:
            raise ValueError('prediction archive changed')
        y=np.asarray(true_labels)
        if y.ndim!=1 or y.shape!=(len(record['sample_hashes']),) or y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>9):
            raise ValueError('matching user-supplied integer labels 0..9 required')
        reviewed=datetime.now(timezone.utc); scored_at=datetime.now(timezone.utc)
        with np.load(pred_path,allow_pickle=False) as archive:
            if set(archive.files)!=expected_keys: raise ValueError('prediction archive is missing or adds a model row')
            predictions={key:archive[key].copy() for key in expected_keys}
        scored_manifests={}; score_results={}; labels_hash=hashlib.sha256(np.ascontiguousarray(y,dtype='<i8').tobytes()).hexdigest()
        canonical_samples=None
        for key in sorted(expected_keys):
            manifest_path=self.directory/record['prediction_manifests'][key]
            if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=record['prediction_manifest_sha256'][key]:
                raise ValueError(f'{key} prediction manifest changed')
            _,predicted=read_role_manifest(manifest_path)
            samples=tuple(item.sample_hash for item in predicted)
            if samples!=tuple(record['sample_hashes']) or (canonical_samples is not None and samples!=canonical_samples):
                raise ValueError('prediction manifests do not identify the same ordered batch')
            canonical_samples=samples
            manifest_predictions=np.asarray([item.prediction for item in predicted],dtype=np.int64)
            if not np.array_equal(manifest_predictions,predictions[key]):
                raise ValueError(f'{key} prediction manifest differs from archived predictions')
            scored_records,summary=score_batch_predictions(predicted,y,reviewed_utc=reviewed,scored_utc=scored_at)
            protocol,model_key=key.split('__',1)
            row,architecture=model_key.rsplit('__',1)
            name=f'{batch_id}_{self._protocol_name(protocol)}_{row}_{architecture}_scored.json'
            write_role_manifest(self.directory/name,scored_records,image_root='.')
            scored_manifests[key]=name
            score_results[key]=dict(protocol=protocol,row=row,architecture=architecture,
                sample_count=summary.sample_count,correct_count=summary.correct_count,
                accuracy=summary.accuracy,metrics=metrics(y,predictions[key]))
        score_hashes={key:hashlib.sha256((self.directory/name).read_bytes()).hexdigest()
                      for key,name in scored_manifests.items()}
        record.update(status='scored',label_source='user',true_label_sha256=labels_hash,
            reviewed_utc=reviewed.isoformat().replace('+00:00','Z'),scored_utc=scored_at.isoformat().replace('+00:00','Z'),
            scores=score_results,scored_manifests=scored_manifests,scored_manifest_sha256=score_hashes)
        write_json(self._status_path(batch_id,'scored'),record)
        return score_results

    def promote_batch(self,batch_id,*,final_acceptance_locked=False):
        from assignment2.research_v2.dataset_roles import promote_scored_batch,read_role_manifest,write_role_manifest
        if batch_id=='B4': raise ValueError('B4 is locked-final and can never be promoted')
        if batch_id not in ('B1','B2','B3'): raise ValueError('only B1-B3 may be promoted')
        scored_path=self._status_path(batch_id,'scored')
        if not scored_path.exists() or self._status_path(batch_id,'promoted').exists():
            raise ValueError('promotion requires one complete scored batch and no previous promotion')
        record=json.loads(scored_path.read_text(encoding='utf-8'))
        expected_keys={self._prediction_key(p,m) for p in PROTOCOLS for m in MODEL_KEYS}
        if (set(record.get('scored_manifests',{}))!=expected_keys
            or set(record.get('scored_manifest_sha256',{}))!=expected_keys
            or set(record.get('scores',{}))!=expected_keys or record.get('label_source')!='user'):
            raise ValueError('all twenty model scores and user-label archives are required before promotion')
        prediction_record=json.loads(self._status_path(batch_id,'predicted').read_text(encoding='utf-8'))
        pred_path=self.directory/prediction_record['prediction_archive']
        if hashlib.sha256(pred_path.read_bytes()).hexdigest()!=prediction_record.get('predictions_sha256'):
            raise ValueError('prediction archive changed after scoring')
        if set(prediction_record.get('prediction_manifests',{}))!=expected_keys:
            raise ValueError('all twenty prediction manifests are required before promotion')
        with np.load(pred_path,allow_pickle=False) as archive:
            if set(archive.files)!=expected_keys: raise ValueError('prediction archive schema changed')
            predictions={key:archive[key].copy() for key in expected_keys}
        labels_by_key={}; rows_by_key={}; now=datetime.now(timezone.utc)
        for key in sorted(expected_keys):
            score_file=self.directory/record['scored_manifests'][key]
            if hashlib.sha256(score_file.read_bytes()).hexdigest()!=record['scored_manifest_sha256'][key]:
                raise ValueError(f'{key} score manifest changed')
            _,scored=read_role_manifest(score_file)
            pred_file=self.directory/prediction_record['prediction_manifests'][key]
            if hashlib.sha256(pred_file.read_bytes()).hexdigest()!=prediction_record['prediction_manifest_sha256'][key]:
                raise ValueError(f'{key} prediction manifest changed')
            _,predicted=read_role_manifest(pred_file)
            if (tuple(item.sample_hash for item in scored)!=tuple(record['sample_hashes'])
                or tuple(item.sample_hash for item in predicted)!=tuple(record['sample_hashes'])
                or tuple(item.prediction for item in scored)!=tuple(item.prediction for item in predicted)
                or not np.array_equal(np.asarray([item.prediction for item in scored]),predictions[key])):
                raise ValueError(f'{key} scored records differ from immutable prediction archive')
            labels_by_key[key]=tuple(item.label for item in scored); rows_by_key[key]=scored
        if len(set(labels_by_key.values()))!=1 or any(any(label is None for label in values) for values in labels_by_key.values()):
            raise ValueError('all twenty model scores must share the same user-supplied true labels')
        prior_states=self._prior_states(); promoted_manifests={}
        # This fixed manifest carries role/label provenance for downstream fitting;
        # it is not a model selection and the other nineteen scored archives remain recorded.
        carrier='N0__NB'
        for protocol in PROTOCOLS:
            key=self._prediction_key(protocol,carrier)
            promoted=promote_scored_batch(rows_by_key[key],promoted_utc=now,prior_batch_states=prior_states)
            name=f'{batch_id}_{self._protocol_name(protocol)}_promoted.json'
            write_role_manifest(self.directory/name,promoted,image_root='.')
            promoted_manifests[protocol]=name
        promoted_hashes={protocol:hashlib.sha256((self.directory/name).read_bytes()).hexdigest()
                         for protocol,name in promoted_manifests.items()}
        record.update(status='promoted',promoted_utc=now.isoformat().replace('+00:00','Z'),
            promoted_manifests=promoted_manifests,training_manifest_carrier_model_key=carrier,
            promoted_manifest_sha256=promoted_hashes,
            training_manifest_carrier_semantics='fixed label-provenance carrier only; all registered models were scored; no model winner')
        write_json(self._status_path(batch_id,'promoted'),record)
        return record

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','development','freeze','final'])
    parser.add_argument('--run-id')
    parser.add_argument('--approved-lock-sha256')
    args=parser.parse_args()
    if args.stage in ('smoke','development'):
        if args.run_id: raise SystemExit('--run-id is generated automatically for new runs')
        print(development(smoke=args.stage=='smoke'))
    elif args.stage=='freeze':
        if not args.run_id: raise SystemExit('freeze requires --run-id from a completed full development run')
        freeze_final(args.run_id)
    else:
        if not args.run_id or not args.approved_lock_sha256:
            raise SystemExit('final requires --run-id and a coordinator-reviewed --approved-lock-sha256')
        final_evaluation(args.run_id,args.approved_lock_sha256)
