# C-level uncertainty and controlled failure analysis

These entry points only load existing checkpoints. They do not train models or
modify existing attacks, evaluation scripts, checkpoints, CSVs or figures.
No assignment PDF was found, so the requirements were checked against the task
in the request, not independently against the course assignment.

## Current gradient execution: deterministic cuDNN kernels

Gradient collection now uses `torch.backends.cudnn.flags(deterministic=True,
benchmark=False)` locally for warm-up, ordinary attack timing and tracing. The
context restores the caller's flags even on failure. Confidence collection and
existing attack implementations are unchanged. This selects different convolution
kernels without changing PGD updates, the loss, model weights or cache rules.
The strict replay check and rho-zero relative-gradient tolerance (1e-4) remain.

This fixes the second final-batch failure: seed 1 previously exceeded the tolerance
with relative error 0.000108096. Three repeated deterministic checks at the same
40-image batch gave identical adversarial outputs and zero relative gradient
error. The old stochastic replay audit alone was insufficient to resolve the
full-recomputation gradient comparison.

Each newly collected gradient archive records `gradient_protocol` and
`execution_backend` with the actual cuDNN flags. Completed legacy archives are
never rewritten. Resuming into the old directory therefore preserves a mixture
of kernel settings. Reports explicitly warn about this, count deterministic and
legacy batches per operating point, and write `backend_batches.csv` with timing,
sample count and protocol for each batch. Do not interpret mixed timings as a
uniform deterministic benchmark. The earlier 14-minute GPU-time estimate does
not apply to this kernel selection, which can be slower.

To resume the existing results, use the same collection command. For uniform
kernel settings across a publication experiment, choose a fresh output root
such as `results/c_level_deterministic`; existing results remain available.

Validation completed: seven unit tests passed. The GPU regression passed all
120 model/threshold cases (20 checkpoints times six thresholds) in 245.6 seconds;
all rho-zero relative gradient errors were zero and ordinary/traced outputs
agreed. Seed 1's missing final-batch archives were recovered without rewriting
completed results. The two-cohort recovery report is in
`results/c_level_fix_validation/deterministic_recovery_report/`.

The optional real-checkpoint GPU regression exercises the final 40 images of the
1,000-image subset across both datasets, both training regimes, seeds 0–4 and all
six thresholds. It writes no experimental archives:

```bash
.venv/bin/python -m unittest discover -s tests -p test_c_level.py
.venv/bin/python -m unittest discover -s tests -p test_c_level_cuda.py
```

## Setup and smoke tests

Run from `/home/mathias/ml-project` using the existing environment:

```bash
uv pip install -r portfolio/c_level/requirements.txt
.venv/bin/python -m unittest discover -s tests -p test_c_level.py
.venv/bin/python -m portfolio.c_level.run confidence --seeds 0 --smoke-test --workers 0 --device cuda:0 --output results/c_level_smoke_new
.venv/bin/python -m portfolio.c_level.run gradients --seeds 0 --smoke-test --workers 0 --device cuda:0 --output results/c_level_smoke_new
.venv/bin/python -m portfolio.c_level.report --input results/c_level_smoke_new/confidence --output results/c_level_smoke_new/confidence_report
.venv/bin/python -m portfolio.c_level.report --input results/c_level_smoke_new/gradients --output results/c_level_smoke_new/gradient_report
```

Smoke mode uses four real test images and three iterations per cohort. It is a
pipeline check, not an estimate of attack performance. Both datasets and both
training regimes run by default. `--device cpu` is supported. Keep batch size 64
to reuse the saved calibration: actual smoke batches contain only four images.

## Full uncertainty analysis

To regenerate only the report figures from existing per-seed statistics, run:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.c_level.report \
  --plot-only --input results/c_level/confidence_report \
  --output figures/uncertainty_achieved_v2
```

Choose a new output directory if that destination already exists. This command
loads no models and runs no attacks. It exports three combined 2×2 figures as
vector PDFs and 300-dpi PNGs: successful adversarial confidence, all-example MSP
detection AUROC, and paired-success MSP detection AUROC. All use the architecture
figure's shared styling, one legend, shared axis labels/limits and mean ± sample
SD across seeds. AUROC uses adversarial inputs as the positive class and
`1 - maximum softmax probability` as the detector score; 0.5 is marked for reference.

Each achieved cost is the saved attack's `forward_macs` divided by the matching
dataset, architecture, training regime and seed's Full PGD-20 `forward_macs`.
The sample counts must match and the stored `compute_fraction` must agree.
The x and y summaries use the same valid seeds for each metric. Missing costs
are omitted and reported; requested budgets are never substituted. Requested
budget remains a configuration identifier, so coincident operating points are
neither shifted nor pooled into additional seeds. Horizontal error bars show
the achieved-cost SD. These estimates cover executed convolution/linear attack
forwards, excluding backward work, cache/threshold overhead and scoring forwards.

`plotted_points.csv` records the exact plotted means, SDs and seed IDs;
`plot_audit.txt` reports missing measurements, seed coverage and overlaps.
Original result tables and figures remain unchanged.

The combined gradient-trace figures can likewise be generated using only the
saved `gradient_report_v3` tables:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.c_level.plot_gradients \
  --input results/c_level/gradient_report_v3 \
  --output figures/gradient_diagnosis_v3
```

This creates `gradient_cosine_combined.pdf/png` and the appendix figure
`gradient_cosine_vs_rho_combined.pdf/png`. Select a fresh output directory for
subsequent renders. `--no-rho-labels` removes the sparse threshold annotations.
The script uses the original aggregate's `cosine_*` and
`trace_compute_fraction_*` statistics, including each metric's seed count,
and checks them against the per-seed table. Negative values and error bars
remain visible through shared limits. `plotted_points.csv` records the exact
plotted statistics and `plot_audit.txt` documents full-recomputation checks,
missing observations and recorded replay/backend limitations. No ordinary
attack MACs substitute for trace measurements. The exact gradient is computed
at the same input as the cached gradient during the trace.

```bash
.venv/bin/python -m portfolio.c_level.run confidence --datasets cifar10 svhn --regimes clean pgd --seeds 0 1 2 3 4 --attacks full_pgd early_stopped_pgd spiking_pgd --budgets 0.25 0.5 0.75 --samples 0 --batch-size 64 --device cuda:0 --output results/c_level
.venv/bin/python -m portfolio.c_level.report --input results/c_level/confidence --output results/c_level/confidence_report
```

`--samples 0` uses the full test split (10,000 CIFAR-10, 26,032 SVHN).
The default sample limit is 1,000. For a single-seed pilot, use `--seeds 0` and
a separate output directory. Full PGD is collected once per cohort/batch, without
budget duplication. A shared rho is executed once. Early PGD results with equal
step counts share an execution, including reuse of full PGD at 20 steps.

## Controlled failure diagnosis

```bash
.venv/bin/python -m portfolio.c_level.run gradients --datasets cifar10 svhn --regimes clean pgd --seeds 0 1 2 3 4 --rhos 0 0.001 0.005 0.01 0.02 0.03 --samples 1000 --batch-size 64 --device cuda:0 --output results/c_level
.venv/bin/python -m portfolio.c_level.report --input results/c_level/gradients --output results/c_level/gradient_report
```

For a 64-image, single-model, full-20-step pilot:

```bash
.venv/bin/python -m portfolio.c_level.run gradients --datasets cifar10 --regimes clean --seeds 0 --samples 64 --workers 0 --device cuda:0 --output results/c_level_pilot_new
```

Rho zero always runs first, even when omitted from `--rhos`. Collection stops if
the maximum relative gradient L2 error at full recomputation exceeds 1e-4 or is
nonfinite. Inspect the error before relaxing this check.

## Reuse and implementation decisions

- `portfolio.attacks.pgd` and `spiking_pgd` are called directly. No copied attack
  loop, changed loss, altered cache decision or new attack algorithm is used.
- Checkpoints/data/seeding/device selection come from `portfolio.common`.
  The `_lr003` SVHN PGD cohort matches `portfolio.report_data`. To deliberately
  choose the original SVHN PGD models, pass `--svhn-pgd-suffix ''` with a matching
  calibration directory or explicitly supplied training-calibrated thresholds.
- Saved baseline calibrations come from `results/sensitivity/epsilon/batches`.
  Dataset, architecture, regime, seed, epsilon, step size, iteration count, batch
  size and checkpoint size/mtime must match. All 20 current checkpoints passed
  this check. Threshold selection never uses test accuracy. Checkpoint SHA-256
  is recorded in each new run. `--budget-rhos` can supply one previously calibrated
  rho per requested budget when changing the calibration source/batch size.
- Early PGD uses the existing `matched_pgd_steps` rule on each batch's achieved
  Spiking-PGD MAC fraction. Selecting only early PGD still runs Spiking-PGD to
  measure that matching cost; this supporting run is cached but omitted from the
  selected attack's report.
- Executed Conv2d/Linear forwards are counted through existing `forward_counter`
  and their observed tensor shapes. Full PGD cost is full-forward MACs times
  iterations; early PGD scales this by its actual iteration count. These counts
  exclude backward operations, threshold comparisons, cache copying and other
  non-Conv/Linear work; they are not total FLOPs or hardware profiler counters.
- `observe_gradients` instruments autograd in a separate trace pass of the
  existing attack. A separately copied plain model supplies the exact gradient
  at the identical perturbed input, using the same weights, labels and mean
  cross entropy. The reference forward cannot access the Spiking-PGD cache.
  Replay agreement is audited at tolerance 1e-6. If a traced replay differs,
  an additional ordinary replay tests whether the backend itself is repeatable.
  Collection still stops when that ordinary replay agrees but tracing differs.
  If ordinary runs also disagree, collection records that non-repeatability
  rather than attributing the discrepancy to instrumentation. This does not
  establish that every numerical difference is caused by the GPU backend;
  exact/cached gradients remain paired at the same traced input regardless.
- A seeded test permutation fixes indices across thresholds, regimes and training
  seeds. The same attack RNG is reset for every threshold/budget within a batch.
  Changing batch size changes the initial perturbation stream and the batch-level
  reuse decisions, so it is a different protocol.
- Timing uses the existing CUDA-synchronized wall-clock timer, after warm-up.
  `seconds` measures the attack (including lightweight MAC counting for spiking),
  excluding final classifier evaluation, data loading and saving. `trace_seconds`
  includes exact-gradient comparisons and CPU transfers and is reported separately.
- Confidence is maximum softmax probability. Success requires clean correctness
  and adversarial incorrectness. Robust accuracy uses all evaluated images.
  Within-seed confidence SD uses ddof=1; empty successful sets retain NaN means,
  medians, SDs and paired AUROC, and a singleton successful set has undefined SD.
  A denominator of zero gives undefined attack success rate.
- Detection uses sklearn `roc_auc_score` with score `1 - MSP`, adversarial positive
  and clean negative. The all-example and successful-paired protocols are separate.
  AUROCs below 0.5 remain below 0.5; the score is never reversed.
- Seed aggregation weights training seeds equally, not images. SD uses ddof=1;
  two-sided 95% intervals use Student's t with n-1 degrees of freedom, separately
  for each metric's available seeds. `*_n` and `training_seeds` expose missing
  statistics or pilot runs. Single-seed SD/CI remain undefined. Intervals are
  descriptive and not corrected for multiple comparisons.
- Gradient metrics average equally over images and attack steps, including the
  first step's full recomputation. Cosine is undefined for zero gradients;
  sign agreement includes coordinates where both signs are zero. L2 magnitudes
  refer to the actual mean-cross-entropy gradients and therefore scale inversely
  with batch size (including the smaller final batch). Interpret magnitude with
  this caveat; cosine and sign metrics do not have that scaling problem.

## Outputs and resuming

Collection writes immutable configuration and tensor archives under:

```text
results/c_level/confidence/{dataset}_resnet18_{clean|pgd}_seed{seed}/
results/c_level/gradients/{dataset}_resnet18_{clean|pgd}_seed{seed}/
```

Each directory contains `config.json`, `batchNNNNN_clean.pt` (labels, image
indices, clean logits and full MACs), and per-attack or per-rho `.pt` archives
(adversarial logits, time, MACs and parameters). Gradient archives additionally
contain per-image/per-step metrics, layer decisions and trace time.

Rerun the exact collection command to resume: existing archives are reused;
configuration mismatches are rejected. Files are atomically published with
no-overwrite storage from `portfolio.advanced.common`. An interrupted attack
repeats only that unfinished operating point; previously completed attacks are
preserved. Warm-up still runs on resumption.

Reports contain `per_seed.csv`, `aggregate.csv`, `summary.tex`, sample-level CSV
shards in `raw/`, and PDF/PNG figures in `figures/`. Confidence reports additionally
contain `distributions.csv`; gradient reports contain
`layer_recompute_per_seed.csv` and `layer_recompute_aggregate.csv`.
Confidence distributions show per-seed histogram means with SD bands. Other plots
show seed means and SD error bars (a pilot has no defined SD). AUROC figures
explicitly distinguish both protocols. Colours/style come from
`portfolio.plot_style`, matching the current report.

Reports reject incomplete cohorts, duplicate indices and mixed protocols, and
preserve all existing output files. Use a fresh report output directory after
adding cohorts or if report generation was interrupted. Collection is resumable;
report rendering deliberately does not overwrite previous figures/tables.
Shared executions have the same recorded timing at several budget labels; do
not sum those labels to estimate collection runtime.

## Validation and measured pilot

Validation on the available RTX 4070:

- Four unit tests passed: success conditioning/AUROC direction/undefined metrics,
  gradient/trajectory/cache-accounting invariants, seed intervals and no-overwrite
  storage.
- A simulated interrupted run restored a missing attack archive while preserving
  every existing archive byte and modification time.
- Real-data, four-image smoke collection passed for both datasets and regimes,
  with reports producing tables and all five required figure types (both AUROC
  protocols receive separate figures). All runs use training seed zero.
- A 64-image CIFAR-10 standard-model pilot used all six thresholds and 20 steps.
  The largest rho-zero relative gradient error was 4.89e-8. Ordinary attack passes
  totalled 1.003 s and instrumented passes 1.601 s.
- A matching confidence pilot needed about 0.425 s across unique attack executions.
  Reused early/full results are not counted again in this total.

Linear extrapolation of those GPU timings suggests about **14 minutes** for the
20-cohort, 1,000-image gradient experiment (including tracing), and **40 minutes**
for full-test uncertainty collection across all 20 models. These are rough
GPU-timing estimates from one model and one batch, not measured full-run times.
Dataset loading, Python orchestration, serialization, report generation, hardware
contention and different reuse decisions add uncertainty/overhead.

The checked artifacts are under `results/c_level_smoke/` and
`results/c_level_pilot64/`. Final smoke figures/tables are in
`confidence_report_final/` and `gradient_report_final/` under the smoke
root. These are validation artifacts, not five-seed experimental conclusions.

Supplementary operator-level runtime profiling is deferred. The implemented
MAC/time and layer-decision measurements can establish a runtime discrepancy,
but do not attribute it quantitatively to backward kernels, comparisons, memory
copies or synchronization. The existing implementation does perform tensor-to-
Python threshold decisions, cache clones and surrogate backward work; treating
any one as the cause requires a separate profiler experiment. No B/A-level
training or full-scale experiment was launched.

## Historical recovery from GPU replay disagreement (final partial batch)

The initial recovery below predates the deterministic-kernel fix documented
above. Its replay audit remains diagnostic, but new GPU collection requires
traced replay agreement under deterministic cuDNN kernels.

A real 1,000-image run failed on the final 40-image CIFAR-10 batch because the
original replay-equality assertion was too strong for the configured backend.
Two ordinary, uninstrumented attacks with identical seeds also differed: maximum
pixel difference 0.0624651 in a direct reproduction. Seeded random starts alone
do not guarantee bitwise GPU repeatability; sign-based PGD can amplify small
numerical differences. The configured run uses nondeterministic algorithms.

The revised collector preserves completed archives and records
`trajectory_mismatch`, `trajectory_max_abs_difference`, and
`ordinary_repeat_max_abs_difference` for new archives. A mismatch triggers an
additional ordinary attack, outside all recorded attack timing. It is accepted
only when that ordinary replay also fails to reproduce the original output.
This removes a false attribution to instrumentation, without increasing either
the replay tolerance or the rho-zero gradient tolerance.

New archives save `trace_logits` and `trace_forward_macs` separately. Reports
include traced robustness, traced MAC fraction and replay diagnostics, and use
the traced MAC fraction for gradient-vs-cost plots. `seconds` and
`robust_accuracy` continue to describe the ordinary pass. Gradient tables show
both ordinary and traced cost/accuracy. Older archives passed replay equality;
their ordinary logits/MACs are used as the trace proxy within that check's
tolerance. Their unrecorded numerical replay differences are left undefined,
not claimed to have been measured as zero. `replay_audited_batches` counts the
new explicit audits. Raw archived gradient metrics always compare exact and
cached gradients at the identical input, never separate attack trajectories.

The failed cohort was resumed successfully, filling only its missing final-batch
archives. Final-batch rho-zero maximum relative L2 gradient error was 8.925e-5,
below the unchanged 1e-4 limit. Six regression tests passed, including replay
audit logic and ensuring incomplete inputs create no report outputs. A validation
report for this single cohort is in `results/c_level_fix_validation/gradient_report/`;
it is not a complete five-seed report. Report generation now preflights every
available cohort before creating any output. Previously created config-only
report directories are preserved; select a new report directory after completing
all cohorts.

Resume the full experiment, then report only if collection succeeds:

```bash
.venv/bin/python -m portfolio.c_level.run gradients --samples 1000 --batch-size 64 --device cuda:0 --output results/c_level &&
.venv/bin/python -m portfolio.c_level.report --input results/c_level/gradients --output results/c_level/gradient_report_v2
```
