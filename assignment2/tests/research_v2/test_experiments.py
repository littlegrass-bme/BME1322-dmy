import sys
from pathlib import Path
import unittest
from unittest import mock
import numpy as np
import hashlib
import json
import tempfile
import gzip
import struct
import csv
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

class SplitTests(unittest.TestCase):
    def test_exact_disjoint_stratified_mnist_counts(self):
        from assignment2.research_v2.experiments import six_folds
        counts=[5923,6742,5958,6131,5842,5421,5918,6265,5851,5949]
        y=np.repeat(np.arange(10),counts)
        folds=six_folds(y)
        self.assertEqual([len(f) for f in folds],[10000]*6)
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)),np.arange(60000))
        supports=np.stack([np.bincount(y[f],minlength=10) for f in folds])
        self.assertTrue(np.all(np.ptp(supports,axis=0)<=1))
        for a,b in zip(folds,six_folds(y)): np.testing.assert_array_equal(a,b)
    def test_inner_is_subset_and_separate(self):
        from assignment2.research_v2.experiments import inner_indices
        y=np.tile(np.arange(10),60); outer_train=np.arange(100,600)
        a,b=inner_indices(y,outer_train)
        self.assertEqual(len(set(a)&set(b)),0)
        self.assertEqual(set(a)|set(b),set(outer_train))
    def test_actual_fit_receives_only_filtered_arrays(self):
        from assignment2.research_v2.experiments import fit_with_role_filter
        model=mock.Mock()
        with mock.patch('assignment2.research_v2.dataset_roles.load_training_manifests',return_value=(np.ones((1,784),dtype=np.uint8),np.array([7]),('train-record',))) as loader:
            fit_with_role_filter(model,np.zeros((2,3)),np.array([0,1]),'manifest','cutoff',data_protocol='teacher+history',current_batch='B1',feature_fn=lambda X:np.ones((len(X),3)))
        self.assertEqual(model.fit.call_args.args[0].shape,(3,3))
        np.testing.assert_array_equal(model.fit.call_args.args[1],[0,1,7])
        self.assertEqual(loader.call_args.kwargs['current_batch'],'B1')
    def test_real_loader_filters_at_actual_fit_boundary(self):
        from assignment2.research_v2.experiments import fit_with_role_filter
        from assignment2.research_v2.dataset_roles import SampleRecord,write_role_manifest
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); records=[]
            for i,(role,batch) in enumerate((('train','B0'),('validation','B1'),('locked-final','B4'),(None,'B0'),('validation','B2'))):
                image=np.zeros((28,28),dtype=np.uint8); image[10,10+i]=255
                h=hashlib.sha256(image.tobytes()).hexdigest(); Image.fromarray(image).save(root/(h+'.png'))
                records.append(SampleRecord(sample_hash=h,image_path=h+'.png',created_utc='2026-10-01T00:00:00Z',
                    batch_id=batch,role=role,label=i,label_source='user'))
            manifest=root/'roles.json'; write_role_manifest(manifest,records)
            model=mock.Mock()
            fitted,chosen=fit_with_role_filter(model,np.zeros((2,3)),np.array([8,9]),manifest,
                '2026-10-13T00:00:00Z',data_protocol='teacher+history',current_batch='B1',feature_fn=lambda X:np.ones((len(X),3)))
            self.assertEqual(len(chosen),1)
            self.assertEqual(chosen[0].role,'train'); self.assertEqual(chosen[0].batch_id,'B0')
            np.testing.assert_array_equal(model.fit.call_args.args[1],[8,9,0])
    def test_stage_does_not_load_test(self):
        from assignment2.research_v2 import experiments as e
        with mock.patch.object(e.data_pipeline,'load_official_test',side_effect=AssertionError('test read')):
            with mock.patch.object(e,'load_train',side_effect=RuntimeError('stop before data')):
                with self.assertRaisesRegex(RuntimeError,'stop before data'): e.development(smoke=True)
    def test_official_test_read_is_claimed_once_even_on_failure(self):
        from assignment2.research_v2 import experiments as e
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp); run_id='teacher-dev-20261013T100000Z-1234abcd'
            run_dir=runs/run_id; run_dir.mkdir(parents=True)
            lock_path=run_dir/'final_lock.json'
            stable_sources={'experiments.py':'a'*64}
            stable_frozen={'assignment2/example.py':'b'*64}
            lock_path.write_text(json.dumps({'source_sha256':stable_sources,
                'frozen_source_sha256':stable_frozen}),encoding='utf-8')
            approved=hashlib.sha256(lock_path.read_bytes()).hexdigest()
            with (mock.patch.object(e,'RUNS',runs),
                  mock.patch.object(e,'source_hashes',return_value=stable_sources),
                  mock.patch.object(e,'frozen_source_hashes',return_value=stable_frozen),
                  mock.patch.object(e.data_pipeline,'load_official_test',side_effect=RuntimeError('blocked before reading official test')) as loader):
                with self.assertRaisesRegex(ValueError,'approved lock hash'):
                    e.final_evaluation(run_id,'0'*64)
                self.assertFalse((run_dir/'official_test_evaluation.claim').exists())
                with self.assertRaisesRegex(RuntimeError,'blocked before reading'):
                    e.final_evaluation(run_id,approved)
                self.assertTrue((run_dir/'official_test_evaluation.claim').is_file())
                with self.assertRaisesRegex(RuntimeError,'already exists'):
                    e.final_evaluation(run_id,approved)
                self.assertEqual(loader.call_count,1)

    def test_final_lock_source_change_is_rejected_before_the_official_loader(self):
        from assignment2.research_v2 import experiments as e
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp); run_id='teacher-dev-20261013T110000Z-9876abcd'
            run_dir=runs/run_id; run_dir.mkdir(parents=True)
            lock_path=run_dir/'final_lock.json'
            lock_path.write_text(json.dumps({
                'source_sha256':{'experiments.py':'a'*64},
                'frozen_source_sha256':{'assignment2/example.py':'b'*64},
            }),encoding='utf-8')
            approved=hashlib.sha256(lock_path.read_bytes()).hexdigest()
            with (mock.patch.object(e,'RUNS',runs),
                  mock.patch.object(e,'source_hashes',return_value={'experiments.py':'c'*64}),
                  mock.patch.object(e,'frozen_source_hashes',return_value={'assignment2/example.py':'b'*64}),
                  mock.patch.object(e.data_pipeline,'load_official_test',side_effect=AssertionError('loader must stay blocked')) as loader):
                with self.assertRaisesRegex(RuntimeError,'source changed since final lock'):
                    e.final_evaluation(run_id,approved)
            self.assertFalse((run_dir/'official_test_evaluation.claim').exists())
            loader.assert_not_called()

class RollingTests(unittest.TestCase):
    @staticmethod
    def _locked_bundles():
        from assignment2.research_v2.experiments import MODEL_KEYS, NAMES, PROTOCOLS, ROWS

        class Model:
            def __init__(self, names, value):
                self.feature_names_ = tuple(names)
                self.value = int(value)

            def predict(self, X):
                return np.full(len(X), self.value, dtype=np.int64)

        bundles = {}
        for protocol_index, protocol in enumerate(PROTOCOLS):
            bundles[protocol] = {}
            for model_index, key in enumerate(MODEL_KEYS):
                row, _architecture = key.rsplit("__", 1)
                columns = ROWS[row]
                bundles[protocol][key] = Model(
                    (NAMES[index] for index in columns),
                    (protocol_index + model_index) % 10,
                )
        versions = {protocol: f"synthetic-{protocol}" for protocol in PROTOCOLS}
        cutoffs = {protocol: "2026-09-30T00:00:00Z" for protocol in PROTOCOLS}
        return bundles, versions, cutoffs

    @staticmethod
    def _batch_input(index):
        X = np.zeros((1, 784), dtype=np.uint8)
        X[0, 20 + index] = 200
        hashes = [hashlib.sha256(X[0].tobytes()).hexdigest()]
        return X, hashes

    def test_two_protocol_predict_score_promote_order_and_b4_never_promotes(self):
        from assignment2.research_v2.experiments import ManualRolling, MODEL_KEYS, PROTOCOLS
        with tempfile.TemporaryDirectory() as tmp:
            rolling=ManualRolling(tmp)
            for i,batch in enumerate(('B1','B2','B3','B4')):
                models,versions,cutoffs=self._locked_bundles()
                X,hashes=self._batch_input(i)
                arguments=dict(cut=0.20,session_id='synthetic-session',transform_version='fixture',
                               created_utc=f'2026-10-{5+i:02d}T00:00:00Z')
                if batch=='B4':
                    with self.assertRaises(ValueError):
                        rolling.predict_batch(batch,X,hashes,models,versions,cutoffs,**arguments)
                rolling.predict_batch(batch,X,hashes,models,versions,cutoffs,
                                      final_selection_locked=(batch=='B4'),**arguments)
                predicted=json.loads((Path(tmp)/f'{batch}.predicted.json').read_text(encoding='utf-8'))
                prediction_bytes=(Path(tmp)/predicted['prediction_archive']).read_bytes()
                expected_keys={f'{protocol}__{key}' for protocol in PROTOCOLS for key in MODEL_KEYS}
                self.assertEqual(set(predicted['prediction_manifests']),expected_keys)
                self.assertEqual(set(predicted['prediction_manifest_sha256']),expected_keys)
                with np.load(Path(tmp)/predicted['prediction_archive'],allow_pickle=False) as archive:
                    self.assertEqual(set(archive.files),expected_keys)
                self.assertIsNone(predicted['label_source'])
                with self.assertRaises(ValueError): rolling.promote_batch(batch)
                with self.assertRaises(ValueError): rolling.score_batch(batch,[0],label_source='prediction')
                scores=rolling.score_batch(batch,np.array([0]))
                self.assertEqual(set(scores),expected_keys)
                self.assertEqual(predicted['shared_cut'],0.20)
                self.assertEqual(set(predicted['protocol_versions']),set(PROTOCOLS))
                if batch=='B4':
                    with self.assertRaisesRegex(ValueError,'never be promoted'):
                        rolling.promote_batch(batch,final_acceptance_locked=True)
                else:
                    promoted=rolling.promote_batch(batch)
                    from assignment2.research_v2.dataset_roles import load_training_data
                    self.assertEqual(promoted['training_manifest_carrier_model_key'],'N0__NB')
                    self.assertIn('no model winner',promoted['training_manifest_carrier_semantics'])
                    self.assertEqual(set(promoted['promoted_manifest_sha256']),set(PROTOCOLS))
                    for protocol,manifest in promoted['promoted_manifests'].items():
                        permitted,y,records=load_training_data(Path(tmp)/manifest,'2026-10-14T00:00:00Z')
                        self.assertEqual(len(permitted),1)
                        self.assertTrue(all(r.role=='train' and r.batch_state=='promoted' for r in records))
                        self.assertEqual(records[0].prediction,0 if protocol=='teacher-only' else 1)
                    # A single protocol's canonical provenance manifest is loaded once,
                    # so each physical sample contributes only one fit row.
                    self.assertEqual(len(set(hashes)),1)
                with self.assertRaises(ValueError):
                    rolling.predict_batch(batch,X,hashes,models,versions,cutoffs,**arguments)
                self.assertEqual((Path(tmp)/predicted['prediction_archive']).read_bytes(),prediction_bytes)

    def test_partial_dual_protocol_artifacts_cannot_be_scored_or_promoted(self):
        from assignment2.research_v2.experiments import ManualRolling, MODEL_KEYS, PROTOCOLS
        expected_keys={f'{protocol}__{key}' for protocol in PROTOCOLS for key in MODEL_KEYS}

        with tempfile.TemporaryDirectory() as first_tmp:
            rolling=ManualRolling(first_tmp)
            models,versions,cutoffs=self._locked_bundles(); X,hashes=self._batch_input(5)
            rolling.predict_batch('B1',X,hashes,models,versions,cutoffs,cut=0.20,
                session_id='fixture-session',transform_version='fixture',created_utc='2026-10-05T00:00:00Z')
            status_path=Path(first_tmp)/'B1.predicted.json'
            predicted=json.loads(status_path.read_text(encoding='utf-8'))
            predicted['prediction_manifests'].pop(sorted(expected_keys)[0])
            status_path.write_text(json.dumps(predicted),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'both|protocol|archive'):
                rolling.score_batch('B1',np.array([0],dtype=np.int64))
            self.assertFalse((Path(first_tmp)/'B1.scored.json').exists())

        with tempfile.TemporaryDirectory() as second_tmp:
            rolling=ManualRolling(second_tmp)
            models,versions,cutoffs=self._locked_bundles(); X,hashes=self._batch_input(6)
            rolling.predict_batch('B1',X,hashes,models,versions,cutoffs,cut=0.35,
                session_id='fixture-session',transform_version='fixture',created_utc='2026-10-05T00:00:00Z')
            score=rolling.score_batch('B1',np.array([1],dtype=np.int64))
            self.assertEqual(set(score),expected_keys)
            status_path=Path(second_tmp)/'B1.scored.json'
            status=json.loads(status_path.read_text(encoding='utf-8'))
            status['scores'].pop(sorted(expected_keys)[0])
            status['scored_manifests'].pop(sorted(expected_keys)[0])
            status_path.write_text(json.dumps(status),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'twenty|score|model'):
                rolling.promote_batch('B1')
            self.assertFalse((Path(second_tmp)/'B1.promoted.json').exists())

    def test_current_batch_cutoff_is_rejected(self):
        from assignment2.research_v2.experiments import ManualRolling
        X,h=self._batch_input(7); models,versions,cutoffs=self._locked_bundles()
        cutoffs={name:'2026-10-05T00:00:00Z' for name in cutoffs}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'precede'):
                ManualRolling(tmp).predict_batch('B1',X,h,models,versions,cutoffs,cut=0.20,
                    session_id='s',transform_version='N',created_utc='2026-10-05T00:00:00Z')

    def test_teacher_only_fit_never_loads_manual_manifests(self):
        from assignment2.research_v2.experiments import fit_with_role_filter
        model=mock.Mock()
        X=np.zeros((3,4),dtype=np.uint8); y=np.array([0,1,2],dtype=np.int64)
        with mock.patch('assignment2.research_v2.dataset_roles.load_training_manifests',
                        side_effect=AssertionError('teacher-only must not load manual data')) as loader:
            fitted,records=fit_with_role_filter(model,X,y,['manifest-a','manifest-b'],
                '2026-10-13T00:00:00Z',data_protocol='teacher-only',current_batch='B2')
        loader.assert_not_called()
        model.fit.assert_called_once()
        np.testing.assert_array_equal(model.fit.call_args.args[0],X)
        np.testing.assert_array_equal(model.fit.call_args.args[1],y)
        self.assertEqual(records,())
        self.assertIs(fitted,model)


class SafeTrainingBoundaryTests(unittest.TestCase):
    @staticmethod
    def _pixel_record(root, index, *, batch_id, role, label, created, **extra):
        from PIL import Image
        from assignment2.research_v2.dataset_roles import SampleRecord
        image=np.zeros((28,28),dtype=np.uint8)
        image[index % 28,(index * 3) % 28]=index + 1
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        (root/'images').mkdir(exist_ok=True)
        Image.fromarray(image).save(root/'images'/(digest+'.png'))
        values=dict(sample_hash=digest,image_path='images/'+digest+'.png',created_utc=created,
            batch_id=batch_id,session_id=None,role=role,transform_version=None,
            label_source='user' if label is not None else None,label=label,
            model_version=None,train_cutoff=None,predicted_utc=None,reviewed_utc=None,
            prediction=None,batch_state=None,scored_utc=None,promoted_utc=None)
        values.update(extra)
        return SampleRecord(**values)

    @staticmethod
    def _unread_record(index, *, batch_id, role, label, created, **extra):
        from assignment2.research_v2.dataset_roles import SampleRecord
        pixels=np.zeros((28,28),dtype=np.uint8); pixels[index,0]=index+1
        digest=hashlib.sha256(pixels.tobytes()).hexdigest()
        values=dict(sample_hash=digest,image_path=f'missing/{digest}.png',created_utc=created,
            batch_id=batch_id,session_id=None,role=role,transform_version=None,
            label_source='user' if label is not None else None,label=label,
            model_version=None,train_cutoff=None,predicted_utc=None,reviewed_utc=None,
            prediction=None,batch_state=None,scored_utc=None,promoted_utc=None)
        values.update(extra)
        return SampleRecord(**values)

    def test_actual_fit_filters_multiple_manifests_before_opening_excluded_images(self):
        from assignment2.research_v2.dataset_roles import write_role_manifest
        from assignment2.research_v2.experiments import fit_with_role_filter
        cutoff='2026-10-10T00:00:00Z'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); m1=[]; m2=[]
            m1.append(self._pixel_record(root,1,batch_id='B0',role='train',label=1,
                created='2026-10-01T00:00:00Z'))
            m1.append(self._unread_record(2,batch_id='B0',role='unassigned',label=2,
                created='2026-10-01T00:00:00Z'))
            m1.append(self._unread_record(3,batch_id='B0',role='train',label=3,
                created=cutoff))
            m2.append(self._pixel_record(root,4,batch_id='B1',role='train',label=4,
                created='2026-10-02T00:00:00Z',transform_version='fixed',model_version='v1',
                train_cutoff='2026-09-30T00:00:00Z',predicted_utc='2026-10-02T00:01:00Z',
                reviewed_utc='2026-10-03T00:00:00Z',prediction=4,scored_utc='2026-10-03T00:01:00Z',
                promoted_utc='2026-10-04T00:00:00Z',batch_state='promoted'))
            m2.append(self._unread_record(5,batch_id='B2',role='validation',label=None,
                created='2026-10-05T00:00:00Z',transform_version='fixed',batch_state='pending_prediction'))
            m2.append(self._unread_record(6,batch_id='B3',role='validation',label=None,
                created='2026-10-06T00:00:00Z',transform_version='fixed',batch_state='pending_prediction'))
            m2.append(self._unread_record(7,batch_id='B4',role='locked-final',label=None,
                created='2026-10-07T00:00:00Z',transform_version='fixed',batch_state='pending_prediction'))
            m2.append(self._unread_record(8,batch_id='mystery',role='train',label=8,
                created='2026-10-01T00:00:00Z'))
            m2.append(self._unread_record(9,batch_id='B0',role='train',label=9,
                created='2026-10-11T00:00:00Z'))
            first=root/'roles-a.json'; second=root/'roles-b.json'
            write_role_manifest(first,m1); write_role_manifest(second,m2)
            model=mock.Mock()
            teacher_X=np.zeros((2,3),dtype=np.uint8); teacher_y=np.array([8,9],dtype=np.int64)
            fitted,selected=fit_with_role_filter(model,teacher_X,teacher_y,[first,second],cutoff,
                data_protocol='teacher+history',current_batch='B2',feature_fn=lambda X:X[:,:3])
            self.assertIs(fitted,model)
            self.assertEqual([(r.batch_id,r.label) for r in selected],[('B0',1),('B1',4)])
            np.testing.assert_array_equal(model.fit.call_args.args[1],[8,9,1,4])
            self.assertEqual(model.fit.call_args.args[0].shape,(4,3))

    def test_duplicate_hashes_across_manifests_fail_before_image_decode(self):
        from assignment2.research_v2.dataset_roles import SampleRecord,DatasetRoleError,write_role_manifest,load_training_manifests
        pixels=np.zeros((28,28),dtype=np.uint8); pixels[1,1]=255
        digest=hashlib.sha256(pixels.tobytes()).hexdigest()
        def rec(path,role):
            return SampleRecord(sample_hash=digest,image_path=path,created_utc='2026-10-01T00:00:00Z',
                batch_id='B0',session_id=None,role=role,transform_version=None,label_source='user',label=1,
                model_version=None,train_cutoff=None,predicted_utc=None,reviewed_utc=None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=root/'a.json'; b=root/'b.json'
            write_role_manifest(a,[rec('missing/a.png','train')])
            write_role_manifest(b,[rec('missing/b.png','validation')])
            with mock.patch('assignment2.research_v2.dataset_roles.Image.open',
                            side_effect=AssertionError('excluded image must not be opened')) as image_open:
                with self.assertRaisesRegex(DatasetRoleError,'duplicate sample_hash'):
                    load_training_manifests([a,b],'2026-10-10T00:00:00Z',current_batch='B1')
            image_open.assert_not_called()

    def test_b0_manifest_is_one_time_snapshot_and_does_not_absorb_future_csv_rows(self):
        from assignment2.research_v2.experiments import initialize_b0_manifest
        from assignment2.research_v2.dataset_roles import read_role_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); csv_path=root/'labels.csv'
            fields=('sample_id','image_path','label','created_utc')
            with csv_path.open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
                for i in range(55):
                    digest=f'{i+1:064x}'
                    writer.writerow(dict(sample_id=digest,image_path=f'images/{digest}.png',
                        label=i%10,created_utc='2026-09-01T00:00:00Z'))
            manifest=initialize_b0_manifest(root)
            _,frozen=read_role_manifest(manifest)
            self.assertEqual(len(frozen),55)
            self.assertTrue(all(r.batch_id=='B0' and r.role=='train' and r.label_source=='user' for r in frozen))
            with csv_path.open('a',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields); digest=f'{999:064x}'
                writer.writerow(dict(sample_id=digest,image_path=f'images/{digest}.png',
                    label=9,created_utc='2026-10-12T00:00:00Z'))
            self.assertEqual(initialize_b0_manifest(root),manifest)
            _,after=read_role_manifest(manifest)
            self.assertEqual(len(after),55)
            self.assertNotIn(f'{999:064x}',{r.sample_hash for r in after})
            provenance=json.loads((root/'v2_provenance.json').read_text(encoding='utf-8'))
            self.assertEqual(provenance['count'],55)
            self.assertFalse(provenance['images_opened_during_import'])


class DevelopmentSmokeIntegrationTests(unittest.TestCase):
    @staticmethod
    def _write_tiny_train_idx(directory,count=60):
        directory.mkdir(parents=True,exist_ok=True)
        labels=(np.arange(count,dtype=np.uint8)%10)
        images=np.zeros((count,28,28),dtype=np.uint8)
        for i,label in enumerate(labels):
            y=2+int(label)*2
            images[i,y:y+2,4+(i%8):7+(i%8)]=200+(i%56)
            images[i,13:15,4+int(label):7+int(label)]=120
        with gzip.open(directory/'train-images-idx3-ubyte.gz','wb') as stream:
            stream.write(struct.pack('>IIII',2051,count,28,28)); stream.write(images.tobytes())
        with gzip.open(directory/'train-labels-idx1-ubyte.gz','wb') as stream:
            stream.write(struct.pack('>II',2049,count)); stream.write(labels.tobytes())

    def test_smoke_run_uses_only_train_idx_and_writes_shared_fold_schema(self):
        from assignment2.research_v2 import dataset_roles,experiments
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data_dir=root/'mnist'; runs=root/'runs'
            self._write_tiny_train_idx(data_dir,60)
            old=runs/'teacher-smoke-20261012T100000Z-11111111'; old.mkdir(parents=True)
            marker=old/'preserve.me'; marker.write_text('synthetic prior artifact',encoding='utf-8')
            opened=[]; real_gzip_open=gzip.open
            def guard(path,*args,**kwargs):
                name=Path(path).name.lower()
                if 't10k' in name or 'test' in name:
                    raise AssertionError(f'official test path opened: {name}')
                opened.append(name)
                return real_gzip_open(path,*args,**kwargs)
            with (mock.patch.object(dataset_roles,'_DEFAULT_MNIST_DATA_DIR',data_dir),
                  mock.patch.object(dataset_roles,'_MNIST_TRAIN_COUNT',60),
                  mock.patch.object(experiments,'RUNS',runs),
                  mock.patch.object(experiments,'frozen_source_hashes',return_value={'fixture.py':'c'*64}),
                  mock.patch('gzip.open',side_effect=guard),
                  mock.patch('builtins.print'),
                  mock.patch.object(experiments.data_pipeline,'load_official_test',
                                    side_effect=AssertionError('official test loader called'))):
                destination=experiments.development(smoke=True)
            self.assertEqual(sorted(opened),['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz'])
            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_text(encoding='utf-8'),'synthetic prior artifact')
            payload=json.loads((destination/'results.json').read_text(encoding='utf-8'))
            self.assertTrue(payload['smoke'])
            self.assertEqual(len(payload['results']),6*5*2)
            self.assertEqual(len(payload['selections']),6)
            self.assertEqual(payload['config']['source_sha256'],experiments.source_hashes())
            self.assertEqual(payload['config']['data_sha256'],payload['data_sha256'])
            expected={(row,arch) for row in ('N0','N1','N1+G','N1+Q','N1+G+Q') for arch in ('NB','BN')}
            for fold in range(6):
                records=[r for r in payload['results'] if r['fold']==fold]
                self.assertEqual({(r['row'],r['architecture']) for r in records},expected)
                selection=payload['selections'][fold]
                self.assertTrue(all(r['cut']==selection['chosen'] for r in records))
                indices=None; truths=None
                for entry in records:
                    with np.load(destination/entry['predictions'],allow_pickle=False) as archive:
                        self.assertEqual(set(archive.files),{'y_true','y_pred','indices'})
                        self.assertEqual(len(archive['y_true']),10)
                        self.assertEqual(len(archive['indices']),10)
                        if indices is None:
                            indices=archive['indices'].copy(); truths=archive['y_true'].copy()
                        else:
                            np.testing.assert_array_equal(indices,archive['indices'])
                            np.testing.assert_array_equal(truths,archive['y_true'])
                    if entry['row']=='N1+G+Q':
                        permutation=entry['permutation']
                        self.assertEqual(permutation['seed'],2026)
                        self.assertEqual(permutation['repeats'],5)
                        self.assertEqual(set(permutation['groups']),{'C+E','H+J','G','Q'})
                        self.assertEqual(permutation['validation_indices_sha256'],entry['validation_indices_sha256'])
                self.assertEqual(len(np.unique(indices)),10)
            with np.load(destination/'split.npz',allow_pickle=False) as split:
                all_indices=np.concatenate([split[str(f)] for f in range(6)])
            self.assertEqual(set(all_indices.tolist()),set(range(60)))

    def test_smoke_cannot_be_frozen_and_never_erases_existing_artifacts(self):
        from assignment2.research_v2 import experiments
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp); run_id='teacher-smoke-20261013T100000Z-22222222'
            destination=runs/run_id; destination.mkdir()
            marker=destination/'results.json'
            marker.write_text(json.dumps({'smoke':True,'config':{'outer_validation_n':10}}),encoding='utf-8')
            with (mock.patch.object(experiments,'RUNS',runs),
                  mock.patch.object(experiments,'frozen_source_hashes',return_value={'fixture.py':'c'*64})):
                with self.assertRaisesRegex(ValueError,'full-size six-fold'):
                    experiments.freeze_final(run_id)
            self.assertEqual(json.loads(marker.read_text(encoding='utf-8'))['smoke'],True)

if __name__=='__main__': unittest.main()
