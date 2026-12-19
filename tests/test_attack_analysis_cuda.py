"""Optional real-checkpoint GPU regression for partial batches (no result writes).

Run explicitly: .venv/bin/python -m unittest discover -s tests -p test_attack_analysis_cuda.py
Requires local CIFAR-10/SVHN test data and the existing 20 ResNet-18 checkpoints.
"""
import copy
from pathlib import Path
import unittest

import torch
from torch.utils.data import DataLoader, Subset

from portfolio.attacks import spiking_pgd
from portfolio.common import load_checkpoint_model, make_dataset
from portfolio.evaluate_attacks import seed_attack
from portfolio.attack_analysis.gradients import deterministic_gradients, observe_gradients
from portfolio.advanced.common import forward_counter
from spiking import SpikingModel


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA regression requires a GPU')
class PartialBatchCudaTest(unittest.TestCase):
    def test_all_checkpoints_and_thresholds_on_last_40_images(self):
        device = torch.device('cuda:0')
        original_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
        for dataset in ['cifar10', 'svhn']:
            data = make_dataset(dataset, 'data', train=False)
            indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(2208))[960:1000]
            x,y = next(iter(DataLoader(Subset(data, indices.tolist()), batch_size=64)))
            x,y = x.to(device),y.to(device)
            for regime in ['clean','pgd']:
                suffix = '_lr003' if (dataset,regime)==('svhn','pgd') else ''
                for seed in range(5):
                    path = Path('checkpoints')/f'{dataset}_resnet18_{regime}_seed{seed}{suffix}.pt'
                    if not path.exists():
                        self.fail(f'Missing integration-test checkpoint: {path}')
                    base,_ = load_checkpoint_model(str(path),device)
                    spike = SpikingModel(copy.deepcopy(base),fold_bn=False).to(device).eval()
                    errors = []
                    with deterministic_gradients(device):
                        for rho in [0.,.001,.005,.01,.02,.03]:
                            with self.subTest(dataset=dataset,regime=regime,seed=seed,rho=rho):
                                seed_attack(seed*1_000_000,15)
                                with forward_counter(spike) as plain_count:
                                    plain,_ = spiking_pgd(spike,x,y,8/255,2/255,20,rho)
                                seed_attack(seed*1_000_000,15)
                                with observe_gradients(spike,base) as (rows,layers,observer):
                                    observer.labels = y
                                    with forward_counter(spike) as trace_count:
                                        traced,_ = spiking_pgd(spike,x,y,8/255,2/255,20,rho)
                                self.assertTrue(torch.allclose(plain,traced,atol=1e-6,rtol=0))
                                self.assertEqual(plain_count,trace_count)
                                self.assertEqual(len(rows),20)
                                if rho == 0:
                                    error = max(float(row['relative_l2_error'].max()) for row in rows)
                                    errors.append(error)
                                    self.assertLessEqual(error,1e-4)
                    self.assertEqual(original_flags,(torch.backends.cudnn.deterministic,
                                                     torch.backends.cudnn.benchmark))
                    print(f'{path.name}: all six thresholds passed; rho=0 max error={max(errors):.3g}',flush=True)


if __name__=='__main__':
    unittest.main()
