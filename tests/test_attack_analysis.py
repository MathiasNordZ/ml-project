"""Scientific invariants for confidence metrics and live-cache gradient diagnosis."""
import copy
import json
import sys
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from portfolio.attacks import spiking_pgd
from portfolio.advanced.common import forward_counter, save_tensor
from portfolio.attack_analysis.gradients import observe_gradients, check_replay, deterministic_gradients
from portfolio.attack_analysis.report import confidence_metrics, detection_auc, aggregate_seeds
from spiking import SpikingModel


class AttackAnalysisTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)

    def test_success_requires_initially_correct_and_paired_auc(self):
        clean = torch.tensor([[4.,0.], [4.,0.], [4.,0.]])
        adversarial = torch.tensor([[0.,8.], [0.,8.], [4.,0.]])
        metrics, (_, _, success) = confidence_metrics(clean, adversarial, torch.tensor([0,1,0]))
        self.assertEqual(success.tolist(), [True,False,False])
        self.assertEqual(metrics['successful_examples'], 1)
        self.assertEqual(metrics['attack_success_rate'], .5)
        self.assertEqual(metrics['detection_auroc_successful_paired'], 0.)
        self.assertTrue(np.isnan(metrics['successful_confidence_std']))
        empty, _ = confidence_metrics(clean, clean, torch.tensor([0,1,0]))
        self.assertTrue(np.isnan(empty['successful_confidence_mean']))
        self.assertTrue(np.isnan(empty['detection_auroc_successful_paired']))
        self.assertEqual(detection_auc([.5], [.5]), .5)

    def test_live_cache_trace_preserves_attack_and_macs(self):
        base = nn.Sequential(nn.Flatten(), nn.Linear(12,8), nn.ReLU(), nn.Linear(8,3)).eval()
        spike = SpikingModel(copy.deepcopy(base), fold_bn=False).eval()
        x, y = torch.rand(2,3,2,2), torch.tensor([0,1])
        for rho in [0., 100.]:
            torch.manual_seed(44)
            with forward_counter(spike) as original_cost:
                expected, _ = spiking_pgd(spike,x,y,.1,.03,4,rho)
            torch.manual_seed(44)
            with observe_gradients(spike,base) as (rows,layers,observer):
                observer.labels = y
                with forward_counter(spike) as traced_cost:
                    actual, _ = spiking_pgd(spike,x,y,.1,.03,4,rho)
            self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(original_cost,traced_cost)
            self.assertEqual(len(rows),4)
            if rho == 0:
                for row in rows:
                    self.assertTrue(torch.allclose(row['cosine'],torch.ones(2),atol=1e-6))
                    self.assertLess(float(row['relative_l2_error'].max()),1e-6)
            else:
                self.assertTrue(all(not layer['recomputed'] for layer in layers if layer['step']>0))

    def test_ci_uses_seeds_and_defined_metric_counts(self):
        frame = pd.DataFrame(dict(dataset=['a']*5, attack=['pgd']*5, seed=range(5),
                                  auc=[.1,.2,.3,.4,.5], confidence=[np.nan]*5))
        result = aggregate_seeds(frame,['dataset','attack'],['auc','confidence']).iloc[0]
        self.assertEqual(result.auc_n,5)
        self.assertAlmostEqual(result.auc_mean,.3)
        self.assertLess(result.auc_ci95_low,.3)
        self.assertEqual(result.confidence_n,0)
        self.assertTrue(np.isnan(result.confidence_mean))

    def test_deterministic_backend_is_scoped_and_restored_on_failure(self):
        with torch.backends.cudnn.flags(deterministic=False, benchmark=True):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                with deterministic_gradients(torch.device('cuda:0')):
                    self.assertTrue(torch.backends.cudnn.deterministic)
                    self.assertFalse(torch.backends.cudnn.benchmark)
                    raise RuntimeError('test failure')
            self.assertFalse(torch.backends.cudnn.deterministic)
            self.assertTrue(torch.backends.cudnn.benchmark)
            with deterministic_gradients(torch.device('cpu')):
                self.assertFalse(torch.backends.cudnn.deterministic)
                self.assertTrue(torch.backends.cudnn.benchmark)

    def test_replay_audit_distinguishes_repeat_failure(self):
        reference = torch.zeros(2,3)
        def unexpected_repeat():
            self.fail('An agreeing trace must not trigger another attack')
        self.assertFalse(check_replay(reference, reference, unexpected_repeat)['trajectory_mismatch'])
        with self.assertRaisesRegex(ValueError, 'ordinary replay agrees'):
            check_replay(reference, torch.ones_like(reference), lambda: reference)
        audit = check_replay(reference, torch.ones_like(reference), lambda: reference+.5)
        self.assertTrue(audit['trajectory_mismatch'])
        self.assertEqual(audit['ordinary_repeat_max_abs_difference'], .5)

    def test_incomplete_report_does_not_publish_output(self):
        from portfolio.attack_analysis.report import main
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/'input'/'cohort'
            source.mkdir(parents=True)
            spec = dict(mode='gradients',sample_limit=1000,subset_seed=2208,batch_size=64,
                        epsilon=8/255,step_size=2/255,steps=20,budgets=[.25,.5,.75],
                        attacks=['spiking_pgd'],rhos=[0.],smoke_test=False,dataset='cifar10')
            (source/'config.json').write_text(json.dumps(spec))
            output = Path(temporary)/'report'
            with patch.object(sys, 'argv', ['report','--input',str(source.parent),'--output',str(output)]):
                with self.assertRaisesRegex(ValueError, 'Incomplete run'):
                    main()
            self.assertFalse(output.exists())

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'archive.pt'
            save_tensor(path,dict(value=1))
            with self.assertRaises(FileExistsError):
                save_tensor(path,dict(value=2))
            self.assertEqual(torch.load(path)['value'],1)


if __name__=='__main__':
    unittest.main()
