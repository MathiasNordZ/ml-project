# Submission workflow for 21 December

Fresh experimental reproduction is now available with
`.venv/bin/python scripts/run_project.py full`; see
[the full protocol, smoke test and resume guide](full-experiments.md).
The workflow below continues to describe the historical `check`/`report` modes.

From the repository root, using the existing recorded environment:

```bash
.venv/bin/python scripts/run_project.py
```

This is a **saved-results reproduction**. It checks inputs and rebuilds the
48 PDF/PNG figure pairs under the original top-level `figures/` directory into
a new destination. It also creates a recorded-compute report. Training, attack
generation and the older smoke/recovery figure collections are outside its scope.
Historical training and backend gaps mean this is not a verified reproduction
of every experiment from raw data.

The default destination is `reproductions/report_<UTC timestamp>/`. Existing
destinations are rejected. A custom destination must be outside the repository
or under `reproductions/`:

```bash
.venv/bin/python scripts/run_project.py --output /tmp/my-report-reproduction
```

The inexpensive check without figure rendering is:

```bash
.venv/bin/python scripts/run_project.py check
```

## What the command checks and produces

1. Compare Python, 50 installed distribution versions, PyTorch CUDA build and
   cuDNN against [environment.tsv](environment.tsv). This checks the observed
   environment without installing or resolving packages. Extra unused packages,
   GPU driver, OS and wheel provenance are outside this version check.
2. Check retained original source/dependencies and all saved datasets,
   checkpoints, results and figures against the pre-cleanup content hashes.
   Missing files, including Git-ignored artifacts, fail the command.
3. Check fixed seeds **0, 1, 2, 3, 4** in all 28 recorded evaluation cohort
   families. Validate saved mean, sample SD and metric counts against per-seed
   tables (9,640 aggregate values in the current snapshot).
4. Run the existing plotters with fresh output paths. The legacy sensitivity
   plotter runs with a fresh working directory and explicit source CSVs to keep
   its hard-coded output directory away from the originals. Training-history
   plots read archived epochs on CPU; they do not train a model.
5. Verify that all 48 expected figure pairs were produced. Existing gaps in
   historical main-report data remain gaps; this does not establish bitwise
   equivalence of old PDF rendering, whose metadata can vary.
6. Produce `compute/compute_report.md`, `compute/per_seed.csv`, and
   `compute/summary.csv`, counting each of the 40 selected model checkpoints once.
   The summary reports mean and sample SD across five seeds. Saved known GPU
   hours and training time whose device was not recorded remain separate.
7. Record the source commit, dirty working-tree state, source hashes, exact
   commands and a log for every step. Any failed step stops the command and leaves
   the partial output for diagnosis. A failed run is not a completed reproduction.

## Deliverable checklist

| Required item | What to submit / verify |
| --- | --- |
| Report | Final report document, with local results distinguished from upstream paper claims; means and sample SD across seeds; achieved forward MACs and runtime reported separately |
| Code repository | Source, these provenance files, the one-command script, and a README showing the command; commit the final version and record its commit ID |
| Fixed seeds | Explicit seeds 0–4 in the saved run inventory and launchers; do not reset historical seeds or change backend flags to force matching results |
| Compute report | Generated compute report and per-seed CSV, including unknown/missing training GPU-hours and excluded workloads |
| Required inputs | Supply an accessible copy of `data/`, `checkpoints/`, `results/`, `figures/` and `logs/`, with relative paths preserved, because most are ignored by Git |
| Environment | Preserve the current environment and its exact version inventory; document a tested installation route on a second machine before claiming a clean installation works |

The current loose requirements and `uv.lock` do not recreate every installed
report dependency. Do not run an unverified sync or upgrade in this environment.
The TSV is an exact observed version inventory, not an installable wheel lock.
A separate environment can later be prepared with these same versions and tested
without changing the recorded environment.

Before submission, test the one command in a second copy with all required
artifacts and the recorded environment. A clone alone is insufficient. Preserve
artifact metadata as well as contents if planning evaluation runs: some existing
evaluation caches also require original absolute paths and mtimes.

## Historical limitations and the new full mode

The existing five-seed launcher does not recreate the revised SVHN PGD cohort.
Some historical ResNet-18 training settings and the complete historical GPU-hour
total were not saved. Gradient archives also mix legacy and deterministic cuDNN
batches. Connecting all launchers into one shell line would conceal these gaps.

A full rerun should use an explicit, verified protocol for every training cohort,
the exact dependency builds, seeds, data preprocessing and attack parameters,
and a fresh output root. Record hardware and per-stage elapsed/device time as
the run proceeds. Compare seed distributions and measured MACs; do not expect
wall-clock times to match on different hardware or alter results to agree.
The new full mode makes these choices explicit in its documented protocol,
records fresh compute and calibration, and preserves the older evidence.
It reproduces the methodology under that protocol; it does not claim to recover
the missing historical settings.

## Validation in this checkout

The default one-command run completed successfully on 13 December in
`reproductions/report_20261213T221154_565263Z/`. It produced all 48 expected
PDF/PNG pairs and passed environment, input, fixed-seed and statistical checks.
The regenerated confidence/gradient plotted-point tables and training-history
tables agree with the saved originals at tolerance 1e-12. Three output-preservation
tests passed, including a symlink redirect check. Original artifacts retained
their sizes and modification times after rendering.

The generated compute report establishes **0.554562 recorded training GPU-hours**
for the 20 selected SmallCNN models on an **NVIDIA GeForce RTX 4070**. Training
GPU-hours for the 20 selected historical ResNet-18 models remain unrecorded;
their saved training elapsed time is available separately. This partial total
must not be described as the complete project's GPU-hours.
