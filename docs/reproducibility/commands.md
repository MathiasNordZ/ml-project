# Commands and their evidence

All commands assume Bash and the repository root `/home/mathias/ml-project`.
They are documentation of existing workflows; training and attack commands were
**not executed during cleanup**. The later [submission workflow](submission.md)
tested figure regeneration into a fresh directory. The existing `.venv/bin/python` is the observed
interpreter. Preserve the environment in [environment.md](environment.md).

`runs.tsv` records explicit per-cohort commands reconstructed from saved configs.
A sensitivity command evaluates all three epsilon/step-size values for its cohort;
multiple rows can therefore have the same command. Commands point to historical
output roots to show the mapping; executing them may write files. Use an isolated
copy or fresh destinations for deliberate new work, and preserve the original
inputs. Saved absolute paths/mtimes can prevent cache reuse after relocation.

## Historical main comparison and training

`scripts/run_five_seeds.sh` loops over seeds 0–4, datasets CIFAR-10/SVHN and methods
clean/PGD. It trains for 20 epochs, using 10 PGD training steps, then evaluates
PGD-20 and matched attacks. It skips existing result files and recognizes the
CIFAR-10 seed-0 aliases. It does **not** recreate the revised `_lr003` SVHN cohort.
Its original interpreter selection is not proof of which environment ran a file.
An explicit interpreter selects the current project environment:

```bash
PYTHON=.venv/bin/python bash scripts/run_five_seeds.sh
```

The training recipe supported by the launcher/current trainer is:

```bash
.venv/bin/python -u -m portfolio.train \
  --dataset "$dataset" --arch resnet18 --method "$method" --seed "$seed" \
  --epochs 20 --attack-steps 10 --epsilon 0.031372549 \
  --step-size 0.007843137 --output "$checkpoint"
```

Current defaults are batch size 128, workers 2, SGD lr=0.1, momentum=0.9,
weight decay=0.0005 and a 20-epoch cosine schedule. The documentation describes
lr=0.03 for revised SVHN PGD; its checkpoints omit the rate. Do not silently
apply it to the original cohort or claim it was verified from metadata.
The checkpoint metadata verifies dataset/architecture/method/seed and 20 epochs;
it cannot verify this entire historical command.

The evaluator recipe from that launcher is:

```bash
.venv/bin/python -u -m portfolio.evaluate_attacks \
  --checkpoint "$checkpoint" --steps 20 --seed "$seed" \
  --epsilon 0.031372549 --step-size 0.007843137 --output "$result"
```

Its current defaults are batch size 64, workers 2, four calibration batches and
budgets 0.25/0.5/0.75. Exact historical flags, including the rho grid, are not in
the main CSVs. The decimal literals above are from the launcher; sensitivity and
C-level configs instead use `8/255` and `2/255` in full floating-point precision.
Do not replace one representation with another when claiming identical settings.

`results/attack_summary.csv` is the original single-seed summary, with this recipe:

```bash
.venv/bin/python -m portfolio.summarize_results \
  --clean-file results/clean_resnet18_equal_compute.csv \
  --adv-file results/adv_resnet18_equal_compute.csv \
  --output results/attack_summary.csv
```

## Sensitivity runs

The four original full-cohort command recipes are:

```bash
.venv/bin/python -u -m portfolio.sensitivity epsilon --device cuda:0
.venv/bin/python -u -m portfolio.sensitivity step_size --device cuda:0
.venv/bin/python -u -m portfolio.sensitivity rho --device cuda:0
.venv/bin/python -u -m portfolio.sensitivity restarts --device cuda:0
```

Saved JSON sidecars, not just defaults, establish both datasets, clean/PGD,
seeds 0–4, test batch size 64, workers 2, no test cap, four unaugmented training
calibration batches and 20 steps. The exact 22-value threshold grid and budgets
are explicit in each reconstructed `runs.tsv` command. Inputs use the checkpoint
suffix `_lr003` for SVHN PGD. Output CSV/JSON pairs live in
`results/sensitivity/{experiment}/batches/`; the summary folders are named in the
guide. Epsilon sweeps 4/8/16 divided by 255, step size sweeps 1/2/4 divided by 255,
rho sweeps all saved candidates, and restarts accumulates 1/3/5 independent starts
at 25% requested budget per start. Epsilon/step-size commands recalibrate; saved
sidecars do not contain a shell-history transcript or code revision.

## Corrected SmallCNN architecture comparison

The printed command record is `logs/smallcnn_corrected_v2.log`. The launcher is:

```bash
bash scripts/run_smallcnn_architecture.sh all
```

It uses seeds 0–4, 20 epochs, batch size 128 and workers 2. CIFAR-10 clean lr=0.1;
SVHN clean and both PGD conditions use lr=0.01. Training attack decimals are the
same literals as the historical launcher, with 10 steps. The 20 final checkpoints
under `checkpoints/smallcnn_flat_corrected_v2/` all save `training_config`.
Compatible models were reused from older directories; `inputs.tsv` records their
`reused_from` fields. All five recorded reuse source paths are still present.
The source run's saved training metadata remains the evidence for reused weights.

The log records these evaluation/report commands:

```bash
.venv/bin/python -u -m portfolio.architecture \
  --run-dir results/architecture_smallcnn_corrected_v2 evaluate \
  --checkpoints checkpoints/smallcnn_flat_corrected_v2 --device cuda:0 \
  --datasets cifar10 svhn --methods clean pgd --seeds 0 1 2 3 4 \
  --batch-size 64 --workers 2 --calibration-batches 4
.venv/bin/python -m portfolio.architecture \
  --run-dir results/architecture_smallcnn_corrected_v2 report
```

The evaluation reuses the 20 matching ResNet-18 epsilon=8 batch files, rather
than running those models again. `configurations.json` lists each reference and
its `reuse` flag. The two architecture-specific rho grids remain distinct.

## Confidence and gradient results

Full confidence collection and its report are documented by saved configs and
the existing C-level README, with this matching recipe:

```bash
.venv/bin/python -m portfolio.c_level.run confidence \
  --datasets cifar10 svhn --regimes clean pgd --seeds 0 1 2 3 4 \
  --attacks full_pgd early_stopped_pgd spiking_pgd --budgets 0.25 0.5 0.75 \
  --samples 0 --subset-seed 2208 --batch-size 64 --device cuda:0 \
  --output results/c_level
.venv/bin/python -m portfolio.c_level.report \
  --input results/c_level/confidence --output results/c_level/confidence_report
```

`--samples 0` means all 10,000 CIFAR-10 / 26,032 SVHN test images. Each cohort's
config saves the checkpoint SHA-256, selected thresholds and exact epsilon-sweep
calibration source. Ordinary full and equivalent early/spiking operating points
can share executions; budget labels are not independent measurements.

```bash
.venv/bin/python -m portfolio.c_level.run gradients \
  --datasets cifar10 svhn --regimes clean pgd --seeds 0 1 2 3 4 \
  --rhos 0 0.001 0.005 0.01 0.02 0.03 --samples 1000 \
  --subset-seed 2208 --batch-size 64 --device cuda:0 --output results/c_level
.venv/bin/python -m portfolio.c_level.report \
  --input results/c_level/gradients --output results/c_level/gradient_report_v3
```

The commands do not explain the full historical backend sequence: collection
resumed after code changes before this cleanup, preserving legacy batches.
A fresh run with the current code would use deterministic cuDNN for all gradient
passes and therefore would not recreate the mixed historical timing protocol.
Workers/warm-up were not saved in cohort configs (current defaults: two/one).
Exact gradients are paired at the same traced perturbed input; gradient plots
use trace MACs, not ordinary-pass cost or requested budgets.

## Diagnostic pilots

The per-dataset PGD learning-rate pilots use this recorded workflow:

```bash
.venv/bin/python -m portfolio.advanced.lr_diagnosis --dataset cifar10 \
  --device cuda:0 --output results/diagnostics/cifar10_smallcnn_pgd10_lr_seed0
.venv/bin/python -m portfolio.advanced.lr_diagnosis --dataset svhn \
  --device cuda:0 --output results/diagnostics/svhn_smallcnn_pgd10_lr_seed0
```

For every individual pilot, `runs.tsv` also reconstructs the underlying
`portfolio.advanced.train` command from `config.json`: five executed epochs with
a 20-epoch cosine horizon, held-out validation fraction 0.1, split seed 2026,
validation seed 17000 and one-restart PGD-20 validation. The SVHN clean sweep has
seed-1 lr=0.1/0.03 and seeds 0–4 at lr=0.01. These pilots are not the final
full-training-split SmallCNN runs. `figures/training_v2/svhn_pilots/config.json`
selects five clean pilots plus a single PGD pilot; only the clean condition has
an across-seed SD. Model-selection histories live in epoch checkpoints.

## Render from saved inputs without training or attacks

Choose a new destination. The submission script wraps these rendering recipes:

```bash
RENDER_DIR=$(mktemp -d /tmp/ml-project-figures.XXXXXX)
.venv/bin/python -m portfolio.plot_report --results-dir results \
  --output-dir "$RENDER_DIR/report"
.venv/bin/python -m portfolio.plot_sensitivity \
  --summary-dir results/sensitivity/epsilon/summary_d84e9281f0b2b881 \
  --output-dir "$RENDER_DIR/epsilon_details"
.venv/bin/python -m portfolio.plot_architecture \
  --run-dir results/architecture_smallcnn_corrected_v2 \
  --output-dir "$RENDER_DIR/architecture"
.venv/bin/python -m portfolio.advanced.plot_diagnosis \
  --output-dir "$RENDER_DIR/diagnostics"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.c_level.report \
  --plot-only --input results/c_level/confidence_report \
  --output "$RENDER_DIR/uncertainty"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.c_level.plot_gradients \
  --input results/c_level/gradient_report_v3 --output "$RENDER_DIR/gradients"
```

`figures.tsv` supplies the training-history render command's exact six source
directories. That renderer reads saved epoch checkpoints; it does not train.
The older `scripts/plot_sensitivity.py` hard-codes `figures/sensitivity_v2` as its
output directory. Its indexed commands are for provenance; use an isolated copy
if rerendering that alternate set to preserve the originals. Some old subset
report commands would include additional cohorts now present in their input
root, so consult saved source lists before reproducing those historical reports.
