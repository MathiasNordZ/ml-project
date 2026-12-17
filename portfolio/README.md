# CIFAR-10 ResNet-18 attack comparison

For the saved five-seed CIFAR-10/SVHN results, corrected SmallCNN runs,
environment snapshot, and figure sources, see the
[reproducibility guide](../docs/reproducibility/README.md).
Run `.venv/bin/python scripts/run_project.py` from the repository root to check
the saved evidence and rebuild the report figures and recorded-compute summary.
See the [submission workflow](../docs/reproducibility/submission.md) for its scope.
For fresh experiments, run `.venv/bin/python scripts/run_project.py full`.
The [full-mode guide](../docs/reproducibility/full-experiments.md) describes the
automatic smoke test, compute estimate, fixed protocol, fresh outputs and resume.
The commands below describe the initial CIFAR-10 workflow; their output names
include historical runs and should not be used to overwrite saved results.

Run commands from the repository root (`ml-project/`). The helper scripts use CIFAR-10 tensors in
`[0, 1]`, `epsilon=8/255`, and a CIFAR ResNet-18. Downloads go under `./data`.

## 1. Train a standard and a PGD-adversarial model

```bash
python -m portfolio.train --dataset cifar10 --arch resnet18 \
  --method clean --epochs 20 --seed 0

python -m portfolio.train --dataset cifar10 --arch resnet18 \
  --method pgd --epochs 20 --attack-steps 10 --epsilon 0.031372549 \
  --step-size 0.007843137 --seed 0
```

These create `checkpoints/cifar10_resnet18_clean_seed0.pt` and
`checkpoints/cifar10_resnet18_pgd_seed0.pt`. For a pipeline smoke run, add
`--epochs 1 --max-train-batches 2 --max-eval-batches 2`; those capped runs are
only for checking the workflow, not final reported results. Choose and report
the actual training duration and hyperparameters.

## 2. Compare attacks on each model

```bash
python -m portfolio.evaluate_attacks \
  --checkpoint ./checkpoints/cifar10_resnet18_clean_seed0.pt \
  --epsilon 0.031372549 --step-size 0.007843137 --steps 20 --rho 0.02 \
  --output ./results/clean_resnet18_attacks.csv

python -m portfolio.evaluate_attacks \
  --checkpoint ./checkpoints/cifar10_resnet18_pgd_seed0.pt \
  --epsilon 0.031372549 --step-size 0.007843137 --steps 20 --rho 0.02 \
  --output ./results/adv_resnet18_attacks.csv
```

For a short initial run, add `--max-batches 2`. Omit it for the full test split.
The evaluator reserves the first four training batches for `rho` calibration
and scores the untouched test split. It chooses a candidate `rho` near each
requested budget, then, on each scored batch, measures Spiking-PGD's actual
MAC-weighted forward compute and sets early-stopped PGD's step count to match
that batch. The step count is integer-valued, so the CSV's `compute_gap` shows
the remaining quantization difference. If several requested budgets choose
the same `rho`, that operating point is evaluated only once. Full PGD at
`--steps` is the 100%-budget reference; `rho=0` is equivalent and is not run
again. To use a different target grid, pass e.g. `--budgets 0.25,0.5,0.75`.
Each CSV row contains per-batch robust-correct counts, elapsed time, requested
budget label, measured compute fraction, step count, and `rho`.

The compute estimate is an estimated MAC-weighted forward-layer fraction. It
does not count virtual-surrogate backward work or guarantee matching
wall-clock time. Report the metric and keep runtime as a separate measurement.

## 3. Summarize the result CSVs

```bash
python -m portfolio.summarize_results \
  --clean-file ./results/clean_resnet18_equal_compute.csv \
  --adv-file ./results/adv_resnet18_equal_compute.csv \
  --output ./results/attack_summary.csv
```

The summary reports robust accuracy as total correct-under-attack examples
divided by total examples, plus example-weighted measured compute and compute
gap. Robust accuracy is a fraction; multiply by 100 for percentage points.

## Scope

This setup compares attacks on a standard and a PGD-trained ResNet-18. It is a
course-scale reproduction, not a claim of exact paper reproduction. Record the
training schedule, test subset, random seed, and compute metric. Use repeated
seeds if time allows.
