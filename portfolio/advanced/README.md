# C-grade and B-grade experiments

These entry points use new files under `portfolio/advanced/`. Run from the project root. Use the GPU commands after the current experiments finish. The seed defaults to 0. Add seeds 1–4 after the protocol and runtime are acceptable.

## Confidence and softmax detection

An attack succeeds here when the clean image is classified correctly and its adversarial version is classified incorrectly. The confidence report includes maximum softmax probability, true-class probability, and entropy on those successful examples. It also records robust accuracy over every scored example and a conditional success rate over clean-correct examples.

The detection score is one minus maximum softmax probability. Adversarial examples are the positive class. `detection_auroc_all` compares every clean input against every attacked input for a given method and operating point. `detection_auroc_successful_paired` uses successful examples and the corresponding clean originals. These are different detection populations. Scores are never flipped to improve AUROC. Ties receive half credit, and an empty successful set produces missing values with an explicit successful-example count.

This maximum-softmax baseline follows [Hendrycks and Gimpel](https://arxiv.org/abs/1610.02136). The positive-score convention follows the [AUROC documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html). AUROC uses a rank statistic implemented with Pandas, avoiding an extra dependency.

The repository’s historical CSVs contain counts and runtimes. No per-example logits, probabilities, or adversarial images were found. Those counts cannot recover confidence or AUROC. Collection therefore runs new attacks once and saves reusable logits. It calibrates thresholds on unaugmented training data and scores final adversarial examples with the plain model. Random starts follow the existing sensitivity evaluator. The archive saves labels, sample indices, clean logits, adversarial logits, model SHA256, protocol, hardware, and achieved compute. Subsequent analysis uses CPU only.

Run one standard CIFAR-10 model:

```bash
.venv/bin/python -u -m portfolio.advanced.confidence collect \
  --checkpoint checkpoints/cifar10_resnet18_clean_seed0.pt \
  --seed 0 --device cuda:0 --output results/c_grade/confidence/cifar10_clean_seed0
.venv/bin/python -m portfolio.advanced.confidence report \
  --archives results/c_grade/confidence/cifar10_clean_seed0/batch*.pt \
  --output results/c_grade/reports/cifar10_clean_seed0
```

Collect all four existing ResNet-18 seed-0 cohorts:

```bash
(
  set -e
  for dataset in cifar10 svhn; do
    for method in clean pgd; do
      suffix=""
      if [[ "$dataset/$method" == svhn/pgd ]]; then suffix="_lr003"; fi
      .venv/bin/python -u -m portfolio.advanced.confidence collect \
        --checkpoint "checkpoints/${dataset}_resnet18_${method}_seed0${suffix}.pt" \
        --seed 0 --device cuda:0 \
        --output "results/c_grade/confidence/${dataset}_${method}_seed0"
    done
  done
)
.venv/bin/python -m portfolio.advanced.confidence report \
  --archives results/c_grade/confidence/*_seed0/batch*.pt \
  --output results/c_grade/reports/seed0
```

Use `--max-batches 1 --calibration-batches 1 --batch-size 2 --workers 0` and a separate output directory for a short smoke run. Collection skips already saved batches when the configuration matches. CPU analysis accepts archives in the documented `torch.save` schema, including previously saved logits in that format. The report checks complete sample coverage for the declared full or capped protocol. Use a fresh report directory when changing sources. The three output tables are `examples.csv`, `per_seed.csv`, and `aggregate.csv`. Aggregation uses one attack seed per training seed and reports sample SD and valid-seed counts. A seed-0 run has undefined across-seed SD.

## Controlled failure diagnosis

The default experiment holds checkpoint, samples, attack steps, perturbation bound, and random initialization fixed. Conditions are ordinary PGD, Spiking-PGD at rho zero, nominal Spiking-PGD, and nominal Spiking-PGD with forced layer recomputation every two or five iterations. The initial iteration always recomputes. The nominal rho is fixed in advance by `--rho`. This experiment explores mechanisms at a declared threshold.

For each condition, the runtime pass has no layer trace hooks or counterfactual forwards. It counts executed Conv2d and Linear MACs. A second pass repeats the same attack with the same initialization, recording per-layer recomputation, cache age, relative input change, and local cached-output error. Counterfactual reference forwards execute only in this trace pass. Its wall time is recorded separately and its reference MACs are excluded from attack cost. A trajectory agreement check guards against trace effects.

```bash
.venv/bin/python -u -m portfolio.advanced.diagnosis \
  --checkpoint checkpoints/cifar10_resnet18_pgd_seed0.pt \
  --device cuda:0 --seed 0 --rho 0.02 --steps 20 \
  --batch-size 32 --max-batches 4 --refresh-periods 2 5 --warmup 1 \
  --output results/c_grade/diagnosis/cifar10_pgd_seed0
.venv/bin/python -m portfolio.advanced.diagnosis \
  --report-directories results/c_grade/diagnosis/cifar10_pgd_seed0 \
  --output results/c_grade/diagnosis_summary/seed0
```

Each batch produces `batchNNNNN.csv` for runtime, accuracy, and achieved MACs, plus `batchNNNNN_layers.csv` for the separate trace. The report writes `per_seed.csv` and `aggregate.csv`. Repeat with the standard checkpoint or SVHN checkpoints to broaden the diagnosis. The full-recomputation Spiking-PGD control estimates wrapper overhead relative to ordinary PGD. Forced refresh changes both cost and attack dynamics, so it identifies associations and intervention effects. It does not isolate cache age from computational budget. Local reference error uses each layer’s current input, rather than an independent full-model trajectory. Layer decisions operate on the entire batch.

## B-grade training

The model and attack implementations are reused. New training runs use 90% of the original training split and reserve a deterministic, stratified 10% validation split. The same split seed, 2026, is used across models, training seeds, and methods. Training retains the dataset’s original augmentation. Validation uses unaugmented inputs. The test split is never loaded by this trainer.

FGSM-RS defaults to a random start followed by one epsilon-sized step. Its step size is configurable using `--fgsm-step-size`. PGD and Spiking-PGD default to 20 attack steps. Attack generation uses evaluation mode and input-only gradients. Parameter updates use a full forward in training mode.

Robust validation always uses ordinary full-recomputation PGD, with fixed validation attack seeds and configurable steps and restarts. An image must be clean-correct and survive all validation restarts to count as robust. Validation RNG state is isolated from subsequent training. The default uses PGD-20 and one restart to limit cost. Consider more restarts for final model evaluation.

Spiking-PGD supports constant rho or normalized exponential decay. For E epochs, the exponential schedule uses t = 0 through E−1 and N = E−1 in the existing `ThresholdScheduler`. It starts at the configured rho and reaches zero on the last epoch. `--rho-decay` controls the exponent, defaulting to 5. At least two epochs are required for exponential decay.

Run all three methods for CIFAR-10, seed 0:

```bash
(
  set -e
  for method in fgsm_rs pgd spiking; do
    .venv/bin/python -u -m portfolio.advanced.train \
      --dataset cifar10 --arch smallcnn_flat --method "$method" --seeds 0 \
      --epochs 20 --attack-steps 20 --validation-steps 20 \
      --validation-restarts 1 --batch-size 128 --lr 0.1 \
      --rho 0.02 --rho-schedule constant --device cuda:0 \
      --output checkpoints/b_grade
  done
)
.venv/bin/python -u -m portfolio.advanced.train \
  --dataset cifar10 --arch smallcnn_flat --method spiking --seeds 0 \
  --epochs 20 --attack-steps 20 --validation-steps 20 --batch-size 128 \
  --rho 0.02 --rho-schedule exponential --rho-decay 5 --device cuda:0 \
  --output checkpoints/b_grade
```

For SVHN use `--dataset svhn --lr 0.03`. For the second architecture use `--arch resnet18`. For five seeds use `--seeds 0 1 2 3 4`. These B-grade models use a reserved validation split, so compare the B-grade methods within that protocol. Historical D-grade models trained on the full training set.

The run directory is `checkpoints/b_grade/DATASET_ARCH_METHOD_SCHEDULE_seedN/`. Every completed epoch gets an immutable `epochNNNN.pt` checkpoint, including optimizer, scheduler, training RNG, loader RNG, history, split hash, and selection state, plus a metric CSV. Rerunning the same command resumes from the latest completed epoch or skips a completed run. Incompatible configurations require a new output root. Checkpoints are never replaced.

`completed.json` identifies the best epoch. `selected.pt` exports the best robust-validation checkpoint in plain-model format for the confidence and diagnosis runners. Every epoch’s clean and robust validation accuracy, train loss and adversarial accuracy, training and validation time, and executed forward MACs are retained.

Plot the full learning curves:

```bash
.venv/bin/python -m portfolio.advanced.plot_training \
  --runs checkpoints/b_grade/cifar10_smallcnn_flat_*_seed0 \
  --output results/b_grade/cifar10_seed0
```

The report writes `history.csv`, `per_seed.csv`, `aggregate.csv`, and `robust_overfitting.pdf/png`. The robust overfitting gap is best robust validation accuracy minus final robust validation accuracy. Keep the default `--patience 0` for full overfitting curves. To enable robust validation early stopping, add `--patience 5 --min-delta 0` and use another output root, such as `checkpoints/b_grade_early_stop`. Early stopping and full-trajectory training are distinct run configurations.

Final held-out test evaluation can use the C-grade collector on a selected checkpoint:

```bash
.venv/bin/python -u -m portfolio.advanced.confidence collect \
  --checkpoint checkpoints/b_grade/cifar10_smallcnn_flat_pgd_constant_seed0/selected.pt \
  --seed 0 --device cuda:0 --output results/b_grade/test/cifar10_pgd_seed0
```

## CPU regression tests and smoke commands

The regression suite hides CUDA and uses synthetic datasets to validate split separation, metrics, resume equivalence, attack steps, no-overwrite behavior, refresh interventions, early stopping, and report generation.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/advanced-matplotlib \
  .venv/bin/python -m unittest discover -s tests -v
```

For a capped smoke run with actual cached CIFAR-10 data:

```bash
smoke_dir=$(mktemp -d /tmp/advanced-smoke.XXXXXX)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m portfolio.advanced.train \
  --dataset cifar10 --method spiking --arch smallcnn_flat --seeds 0 \
  --epochs 2 --rho-schedule exponential --device cpu --batch-size 2 --workers 0 \
  --attack-steps 2 --validation-steps 2 --max-train-batches 1 --max-val-batches 1 \
  --output "$smoke_dir/checkpoints"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m portfolio.advanced.confidence collect \
  --checkpoint checkpoints/cifar10_resnet18_clean_seed0.pt --seed 0 --device cpu \
  --batch-size 2 --workers 0 --steps 2 --max-batches 1 --calibration-batches 1 \
  --rho-candidates 0,1 --output "$smoke_dir/confidence"
.venv/bin/python -m portfolio.advanced.confidence report \
  --archives "$smoke_dir"/confidence/batch*.pt --output "$smoke_dir/report"
```

## Benchmarks and cost planning

Benchmark one training epoch plus its robust validation for each method on the target GPU after the active runs finish. Benchmark outputs use their own root.

```bash
(
  set -e
  for method in fgsm_rs pgd spiking; do
    .venv/bin/python -u -m portfolio.advanced.train \
      --dataset cifar10 --arch smallcnn_flat --method "$method" --seeds 0 \
      --epochs 20 --attack-steps 20 --validation-steps 20 --validation-restarts 1 \
      --batch-size 128 --device cuda:0 --benchmark \
      --output checkpoints/b_grade_benchmark
  done
)
```

Each benchmark prints projected CUDA hours for the requested epoch count, including validation. First-epoch startup, an evolving model, and changing spike fractions make this an estimate. Benchmark the exponential condition separately with `--method spiking --rho-schedule exponential` under another root. Its first epoch has the initial threshold and can underestimate later cost as rho approaches zero.

For one training example, the executed-forward cost is approximately two full model forwards for FGSM-RS, 21 for PGD-20, and 1 + 20f for Spiking-PGD, where f is the achieved attack fraction. Backward work adds substantial time. One-restart PGD-20 validation costs 22 forward equivalents per validation example, including clean and final adversarial scoring.

For SmallCNN, a full forward costs 10,342,400 Conv2d/Linear MACs per image. The expected per-epoch forward totals with the default split are:

| Dataset | FGSM-RS training | PGD-20 training | PGD-20 validation |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 0.931 TMAC | 9.774 TMAC | 1.138 TMAC |
| SVHN | approximately 1.364 TMAC | approximately 14.320 TMAC | approximately 1.667 TMAC |

SVHN’s per-class rounding determines the exact split size. Runtime counters record the actual counts. Across 20 epochs and both datasets, FGSM-RS plus PGD-20 training and validation contribute approximately 640 TMAC. Each additional Spiking-PGD schedule adds approximately 102–538 TMAC, depending on achieved recomputation. These forward totals exclude backward operations, normalization, pooling, and cache handling. Robust validation can dominate the cost of fast FGSM training.

The saved ResNet-18 epsilon-sweep timings give approximately 13.5 minutes of attack generation for the four nominal seed-0-like cohorts together, using the three requested budgets. Confidence collection adds calibration, scoring, and archive I/O. This historical figure is a planning reference, conditional on equivalent hardware and settings. Confidence collection for five seeds is approximately five times that workload. The four-batch diagnosis is deliberately capped. Its counterfactual trace can execute many additional reference forwards, making trace wall time higher than the ordinary attack.

## Limits to report

- Seed 0 validates the pipeline and gives an initial result. Across-seed variability requires additional training seeds. Missing SD with one seed is preserved.
- The held-out split changes the training data count from the D-grade protocol. Training duration and schedules remain configurable.
- PGD validation uses a finite step and restart budget. Stronger final attacks may lower reported robustness.
- Early stopping selects against repeated robust validation. Use the untouched test split once the protocol is fixed.
- MSP is a simple detector and can fail on high-confidence adversarial examples. AUROC describes the declared attack population. The attacks do not optimize against the detector.
- Achieved forward MACs support within-method comparisons. They exclude backward work and do not predict proportional wall-clock savings.
- Diagnostic forced refresh changes achieved compute. Match budgets separately before claiming equal-cost superiority.
- GPU runtime, nondeterminism, contention, and archive compatibility with external formats remain to be checked on the intended GPU. CPU smoke timings provide implementation evidence.
- Saving every epoch supports overfitting analysis and resume. ResNet-18 epoch checkpoints contain model and momentum state and can use roughly 90 MB each, approximately 1.8 GB for 20 epochs per run. SmallCNN epoch files are much smaller.
