import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from assignment2.research_v2.evaluation import grouped_permutation, metrics


class EvaluationTests(unittest.TestCase):
    def test_full_confusion_uses_fixed_ten_labels_and_true_rows(self):
        y=np.arange(10,dtype=np.int64)
        predicted=y.copy(); predicted[2]=7
        result=metrics(y,predicted)
        self.assertEqual(result['labels'],list(range(10)))
        self.assertEqual(result['confusion_orientation'],'true rows, predicted columns')
        self.assertEqual(result['confusion_matrix'][2][7],1)
        self.assertEqual(result['confusion_matrix'][7][2],0)
        self.assertEqual(result['confusion_matrix'],np.bincount(y*10+predicted,minlength=100).reshape(10,10).tolist())
        self.assertTrue(result['complete_class_support'])

    def test_zero_support_rows_are_na_and_observed_macro_is_descriptive(self):
        result=metrics(np.array([1,1]),np.array([1,2]))
        self.assertEqual(result['labels'],list(range(10)))
        self.assertFalse(result['complete_class_support'])
        self.assertIsNone(result['macro_precision'])
        self.assertIsNone(result['macro_recall'])
        self.assertIsNone(result['macro_f1'])
        self.assertIsNone(result['per_class'][0]['precision'])
        self.assertIsNone(result['per_class'][0]['recall'])
        self.assertIsNone(result['per_class'][0]['f1'])
        self.assertEqual(result['per_class'][1]['support'],2)
        self.assertEqual(result['per_class'][1]['recall'],.5)
        self.assertEqual(result['confusion_matrix'][1][2],1)
        self.assertIsInstance(result['observed_class_macro_f1'],float)

    def test_grouped_permutation_uses_fixed_seed_groups_and_never_refits(self):
        class PredictOnly:
            def __init__(self): self.calls=[]
            def fit(self,*_args,**_kwargs): raise AssertionError('permutation must not refit')
            def predict(self,X):
                values=np.asarray(X)
                self.calls.append(values.copy())
                self.assert_joint_groups(values)
                return values[:,0].astype(np.int64)
            @staticmethod
            def assert_joint_groups(values):
                np.testing.assert_array_equal(values[:,0],values[:,1])
                np.testing.assert_array_equal(values[:,2],values[:,3])

        base=np.arange(20,dtype=np.int64)%10
        X=np.column_stack((base,base,base[::-1],base[::-1],base%5,(base*3)%7))
        y=base.copy()
        model=PredictOnly()
        measured=grouped_permutation(model,X,y,['C','E','H','J','G','Q'])
        second=grouped_permutation(PredictOnly(),X,y,['C','E','H','J','G','Q'])
        self.assertEqual(measured,second)
        self.assertEqual(measured['seed'],2026)
        self.assertEqual(measured['repeats'],5)
        self.assertEqual(set(measured['groups']),{'C+E','H+J','G','Q'})
        self.assertEqual(len(model.calls),1+4*5)
        self.assertAlmostEqual(measured['baseline_accuracy'],1.)
        self.assertIn('not causal',measured['interpretation'].lower())
        for values in measured['groups'].values():
            drops=values['drops']
            self.assertEqual(len(drops),5)
            self.assertTrue(np.all(np.isfinite(drops)))
            self.assertAlmostEqual(values['accuracy_drop_mean'],float(np.mean(drops)))
            self.assertAlmostEqual(values['accuracy_drop_std'],float(np.std(drops,ddof=0)))

    def test_invalid_labels_and_shapes_are_rejected(self):
        for y,p in (([],[]),([0],[10]),([1.5],[1]),([0],[0,1])):
            with self.subTest(y=y,p=p):
                with self.assertRaises(ValueError): metrics(y,p)


if __name__=='__main__':
    unittest.main()
