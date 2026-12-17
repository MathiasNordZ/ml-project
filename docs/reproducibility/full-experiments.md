# Full experimental reproduction

From the repository root:

```bash
.venv/bin/python scripts/run_project.py full --device cuda:0 --output reproductions/my-full-run
```

This trains fresh checkpoints and generates new attacks, CSVs, statistics and
figures. Existing `check` and `report` commands retain their historical behavior.
The full command does not require historical results, figures or checkpoints.
Torchvision downloads missing CIFAR-10 and SVHN data. We train all required
models because there is no verified public checkpoint bundle matching these
training seeds, architectures and preprocessing.

Main training now includes [training health checks](training-health.md) for
numerical failures, persistent failure to learn and collapsed checkpoints.
Normal convergence plateaus continue with a warning. The checks preserve the
fixed schedule, seeds and final-epoch selection; they do not tune on test data.

Use the existing environment, or create a separate environment with Python 3.12+
and `python -m pip install -r requirements-full.in`, choosing a PyTorch build
compatible with the local GPU. This dependency list includes the existing
reporters' Pandas, Seaborn and scikit-learn requirements; it is not an exact wheel
lock. Every run records the installed versions, PyTorch/CUDA/cuDNN builds and
source hashes. No package installation or change to an existing environment is
performed by the reproduction command.

## Preflight and compute estimate

The command always runs a separate real-data smoke pipeline first. It trains
eight seed-0 models (both datasets, architectures and training methods), using
two training batches and one epoch. It runs the entire attack grid on one
64-image test batch, including all 20 attack steps and all calibration candidates.
Uncertainty and paired gradient analysis also use 64 real images and PGD-20.
The report's five-epoch pilots run with one training and validation batch per
epoch. Smoke tables and figures are explicitly one-seed/capped validation,
never full experimental evidence.

Eight additional training benchmarks use 128 batches of 128 examples each,
amortizing worker and CUDA startup before projecting training cost. They use
fresh models and the same 20-epoch schedule and first-epoch learning rate.
The resulting `estimate.md` and `estimate.csv` project the full workload from
measured training and attack times and actual train/test sizes. They state all
scaling assumptions. The 0.5–2× planning range is a heuristic, not a statistical
confidence interval. Learned reuse decisions can differ substantially from smoke
models; first-batch startup also affects estimates. Downloads and CPU report
rendering are excluded.

To smoke-test and estimate without starting the full experiments:

```bash
.venv/bin/python scripts/run_project.py full --smoke-only --device cuda:0 --output reproductions/my-preflight
```

The full command prints and saves its estimate before proceeding automatically.
Use `--plan-only` to write configurations and all commands without downloading
datasets or running experiments. CPU smoke is supported with `--device cpu`;
CPU estimates must not be reported as GPU hours.

## Explicit protocol and historical differences

All numerical comparisons use the current implementation in this repository.
The new experiment is a documented methodological reproduction, not a claim of
recovering unrecorded historical flags or bitwise reproducing the paper.

| Component | Full configuration and rationale |
| --- | --- |
| Cohorts | CIFAR-10 and SVHN; clean and PGD training; ResNet-18 and the corrected `smallcnn_flat`; each uses fixed training seeds 0–4: 40 fresh models |
| Main training | 20 full-training-split epochs, batch 128, SGD momentum 0.9, weight decay 5e-4, cosine schedule over 20 epochs, final checkpoint; reuse existing trainer |
| Learning rates | ResNet-18: 0.1 except SVHN PGD 0.03, matching the revised cohort's `_lr003` identity. SmallCNN: CIFAR-10 clean 0.1; both PGD cohorts and SVHN clean 0.01, matching the corrected architecture launcher. Some historical ResNet settings remain unrecoverable; these explicit rates use the recorded launcher and revised cohort recipe. No new test-accuracy tuning is performed |
| Training attacks | Random-start PGD-10, Linf epsilon 8/255, step 2/255. Clean training uses unmodified images. Exact fractions replace historical rounded decimal flags; this numerical difference is intentional and recorded |
| Data | Existing `[0,1]` tensor preprocessing; CIFAR-10 training random crop/flip; no SVHN flip. No input normalization is added. Full test splits: CIFAR-10 10,000, SVHN 26,032 |
| Core comparison | PGD-20, batch 64, epsilon 8/255 and step 2/255; requested budgets 25%, 50%, 75%. Main results reuse the fresh nominal epsilon sweep, avoiding duplicate work. The historical main evaluator used a different random-start indexing convention, so fresh main and nominal sweep now share the sweep's paired streams |
| Budget calibration | Recompute on the first four unaugmented training batches (256 images) for each new checkpoint and epsilon/step setting. Use the evaluator's fixed 22 rho candidates from 0 through 0.03; SmallCNN adds 0.04, 0.06, 0.08, 0.12, 0.2, 0.5, 1. Choose the closest measured forward MAC fraction, never test accuracy. Record achieved budgets and deviations; unattainable targets are not relabelled as achieved |
| Epsilon sweep | 4/255, 8/255, 16/255; step 2/255; recalibrate each setting |
| Step-size sweep | 1/255, 2/255, 4/255; epsilon 8/255; recalibrate each setting |
| Rho sweep | All 22 fixed thresholds, epsilon 8/255, step 2/255; compare with measured-compute-matched early PGD |
| Restart sweep | 1, 3, 5 cumulative starts; 25% requested budget per start; reuse evaluator's paired streams and cumulative failure rule |
| SmallCNN comparison | Fresh 20 SmallCNN cohorts; reference the 20 fresh nominal ResNet epsilon-sweep cohorts, using identical evaluation settings and measured MACs |
| Uncertainty | All 20 ResNet cohorts, full test splits, all three attacks and budgets. Reuse fresh training-set calibration. Existing report computes confidence, paired successful-attack detection and all-example detection separately |
| Gradient failure analysis | All 20 ResNet cohorts; common fixed permutation seed 2208; 1,000 images each; thresholds 0, .001, .005, .01, .02, .03; PGD-20. Reuse the current deterministic-cuDNN observer, ordinary/traced replay checks and unchanged rho-zero relative-error bound 1e-4. Historical mixed-backend archives are not reused |
| LR diagnosis | Both datasets, SmallCNN PGD-10, seed 0, LR .1/.03/.01/.003; first five epochs of a 20-epoch cosine schedule, 10% held-out stratified training split seed 2026, validation stream 17000, PGD-20 validation. Run the existing attack/BatchNorm/gradient audit. These are pilots, not five-seed model comparisons |
| Training curves | SVHN SmallCNN clean seeds 0–4 at LR .01 and the PGD LR .01 seed-0 pilot above, all five epochs, same held-out split. The asymmetric seed counts match the report and remain labelled in the figure |
| Statistics | Within-seed example-weighted accuracy/MAC fractions; arithmetic mean and sample SD across distinct seeds 0–4. Existing report validators check full-split coverage and saved aggregates. One-seed pilot SD remains undefined |

The main trainer reports test accuracy each epoch as a diagnostic; full mode
uses the final epoch and never selects a checkpoint on that test accuracy.
The separate pilots use held-out validation. The fixed protocol should be
registered before reviewing the fresh test results. Do not adjust settings to
make new results agree with historical figures.

## Outputs, resume and preservation

All new files live under the chosen fresh output root. Repository-local output
must be under `reproductions/`; existing destinations are rejected unless
`--resume` is given. Historical evaluators and checkpoints remain unchanged.

```bash
.venv/bin/python scripts/run_project.py full --resume --device cuda:0 --output reproductions/my-full-run
```

Resuming requires the same device, workers, data path, source code and installed
environment. Repeat any custom `--workers` and `--data-dir` values. A per-run
lock rejects concurrent invocations. A surviving child experiment is left
running and blocks resume. Completed outputs are hash-checked before skipping.

- Main training saves optimizer, scheduler and Torch RNG state at epoch
  boundaries. An unfinished epoch repeats from the last checkpoint. Worker
  scheduling and kernels can still prevent bitwise equivalence.
- Sensitivity resumes at a completed dataset/method/seed/setting CSV. An
  interrupted configuration repeats its calibration and test evaluation;
  no existing evaluator is modified to add finer caching.
- Confidence/gradient collection resumes at completed attack archives. Pilot
  training uses the existing per-epoch checkpoints and RNG/split validation.
- Each report attempt writes into a new `staging/` directory. A successful
  attempt is published once; failed reports and logs are retained.

Key outputs:

| Path | Contents |
| --- | --- |
| `configuration.json`, `plan.json`, `commands.txt` | Runtime, source hashes, fixed seeds, every explicit command and parameter |
| `environment_freeze.txt`, `source_hashes.tsv`, `git_*.txt`, `data_hashes.json` | Software, code, working-tree and dataset provenance |
| `smoke/`, `estimate.*`, `smoke_passed.json` | Separate preflight evidence and measured compute projection |
| `experiment/checkpoints/` | All 40 new completed checkpoints; `.resume` files while training |
| Checkpoint siblings `.training_history.*`, `.health.json` | Training curves, monitoring policy and diagnostic pass/fail evidence |
| `experiment/raw/` | Fresh sweep CSV/JSONs, calibration selections, uncertainty/gradient tensor archives and pilot epochs |
| `experiment/results/` | Main and sensitivity per-seed/aggregate CSVs, architecture comparison, uncertainty and gradient reports |
| `experiment/figures/` | Main, sensitivity, uncertainty, gradient and training-pilot PDF/PNG figures; architecture figures are under `experiment/results/architecture/figures/` |
| `state/`, `logs/`, `timings.csv`, `compute_totals.json` | Task attempts, exact logs, training/evaluation process wall seconds and running total GPU hours |
| `training_compute_*.csv`, `compute_report.md` | Final checkpoint training times and five-seed mean/sample SD; complete-run measured compute accounting |
| `experiment_hashes.json`, `completed.json` | Full artifact inventory and completion marker; absent until the full experiment succeeds |

GPU hours mean one GPU allocated for a measured process wall duration, including
loading, calibration, serialization and retries. They do not measure kernel
occupancy. CPU report rendering contributes zero GPU hours. Checkpoint training
times exclude epoch validation and are reported separately. Smoke/pilot costs
are included in the overall total. If abrupt host termination prevents measuring
an attempt's end time, its duration remains unknown and the recorded total is
explicitly a lower bound. Budget-labelled rows that reuse attacks are never
summed to calculate overall process GPU hours.

The plotting entry points read only this run's new results. The normal `report`
mode continues to render historical results. Update the written report only
after a full run has `completed.json`; use the new mean/SD, achieved MACs,
calibration gaps and runtime, and cite the configuration differences above.

## Validation in this checkout

The real-data RTX 4070 preflight completed all 63 tasks in
`reproductions/full_preflight_benchmarked/`, producing 38 fresh PDF/PNG pairs.
Each of the eight additional training benchmarks processed 16,384 images.
Recorded preflight allocation was 0.1436 GPU hours. The projected full run was
27.13 device hours, with a heuristic planning range of 13.57–54.26 hours;
see that run's `estimate.md` and `estimate.csv` for formulas and limitations.
The earlier two-batch-only estimate is retained and explicitly superseded.

Resuming the completed preflight skipped all 63 tasks and preserved the hashes,
sizes and modification times of all 550 smoke artifacts. Eight runner/compute
tests, three historical output-protection tests and seven uncertainty/gradient
invariant tests passed. Full five-seed main/sensitivity adapters separately
rendered 37 figure pairs from archived data into a validation destination;
these are adapter tests, not newly collected full experiments. The unchanged
historical report mode rebuilt all 48 expected figure pairs. A final historical
check verified all 46,487 retained files and all 9,640 saved aggregate statistics.

No full five-seed training/evaluation pipeline was launched during this
implementation. The preflight above predates the added training guard. The
guard changes source/configuration identity (protocol version 2), so preserve
that preflight and start a fresh run using the updated code:

```bash
.venv/bin/python scripts/run_project.py full --device cuda:0 --output reproductions/full_with_health_checks
```
