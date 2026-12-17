# Local experiment guide and provenance

For fresh training and attack generation, use the new
[full experimental reproduction](full-experiments.md):
`.venv/bin/python scripts/run_project.py full`.
The historical inventory and saved-results modes below remain available.

This guide describes the saved course reproduction as inspected on 2026-12-13.
It preserves experiment code, parameters, seeds, preprocessing, dependency files,
checkpoints and results. It does not claim bitwise reproducibility or exact
reproduction of the upstream paper. No expensive experiment was rerun.

Read [initial-state.md](initial-state.md) for the pre-cleanup inventory and hash
method, [environment.md](environment.md) for installed versions and gaps, and
[commands.md](commands.md) for command evidence and figure rendering.
The [submission workflow](submission.md) provides the one-command saved-results
rebuild, fixed-seed checks and recorded-compute report for the 21 December deliverables.

## Find the code

| Location | Purpose |
| --- | --- |
| `portfolio/train.py`, `common.py` | Course trainer; datasets, models, seeds and checkpoint loading |
| `portfolio/attacks.py`, `spiking/` | PGD, Spiking-PGD, activation reuse, surrogate gradients and MAC accounting |
| `portfolio/evaluate_attacks.py` | Original compute-matched attack comparison |
| `portfolio/sensitivity.py`, `architecture.py` | Saved sweeps and focused SmallCNN/ResNet-18 comparison |
| `portfolio/c_level/` | Confidence, detection and paired gradient analysis of existing models |
| `portfolio/advanced/` | Held-out validation training and diagnostic pilots; separate from full-training-split runs |
| `portfolio/report_data.py`, `plot_*.py`, `scripts/plot_sensitivity.py` | Read saved tables and draw figures; `plot_style.py` shares style settings |
| `scripts/run_five_seeds.sh`, `run_smallcnn_architecture.sh` | Historical cohort launchers; the SmallCNN runner prints commands into its log |
| `tests/` | Existing validation; some CUDA tests use real checkpoints and are expensive |
| Root `spiking_*.py`, other root experiment scripts, `docs/index.html`, `assets/` | Upstream paper workflows and presentation; separate from local course results |

The identifiers `smallcnn`, `smallcnn3` and `smallcnn_flat` select different
architectures. The reported corrected architecture comparison uses
`smallcnn_flat` (flattened head), not the earlier global-pooling models.
No directories were moved: current code and archived configurations contain
relative and absolute paths, and sensitivity cache identities include checkpoint
mtime, device and other settings. Keeping paths preserves those references.

## Trace a result to its inputs

The tab-separated files open in Pandas with `pd.read_csv(path, sep="\t")`:

- [inputs.tsv](inputs.tsv): SHA-256 and bytes for all 53 checkpoint files and
  11 cached dataset files; saved cohort fields, epochs, learning rate where
  recorded, and checkpoint reuse source. A hash captured now identifies the
  current file; it is not historical evidence unless a run saved that hash.
- [runs.tsv](runs.tsv): 262 run entries, each linking result path, configuration
  evidence, checkpoint, identity check and command. Commands for 235 entries are
  reconstructed from saved configuration and the current CLI. Twenty SmallCNN
  evaluations also have a printed cohort command in the log. The 27 historical
  main CSVs have no exact saved invocation; their command cells stay empty.
- [figures.tsv](figures.tsv): all 197 local PDF/PNG figure pairs under `figures/`
  and `results/`, their input tables/configs, producer commands and evidence limits.
  Upstream assets are separate and have no verified local training-run lineage.
- [baseline.tsv](baseline.tsv): compact SHA-256 snapshot covering original source,
  dependency files, data and all experiment artifacts, including ignored files.

In `runs.tsv`, `sample_limit` records the image cap for C-level runs, batch cap
for sensitivity/architecture, and executed epoch cap for pilots; zero means no
cap. Historical rows label their observed Full PGD example count explicitly.

For example, `figures/architecture_v2/robust_accuracy_vs_compute.pdf` reads the
architecture tables. Their `configurations.json` names 40 exact batch CSVs:
20 corrected SmallCNN evaluations and 20 reused ResNet-18 epsilon=8 records.
Each batch sidecar names its checkpoint; `runs.tsv` links that checkpoint to its
current SHA-256 and records that saved size/mtime match. SmallCNN checkpoint
`training_config` and `logs/smallcnn_corrected_v2.log` then supply training inputs
and commands. Follow the same chain for any dataset, method and seed.

## Report families

All paths below are relative to the repository root. The detailed per-run and
per-figure rows are authoritative when a family has several versions.

| Report / figures | Exact saved source | Cohorts and command evidence |
| --- | --- | --- |
| `figures/report_v2/main/*` | Root `results/*.csv`, selected by `portfolio.report_data.load_main` | 20 selected ResNet-18 cohorts; historical evaluator/launcher recipe, exact flags unverified |
| `results/attack_summary.csv` | `results/clean_resnet18_equal_compute.csv`, `results/adv_resnet18_equal_compute.csv` | CIFAR-10 seed 0 only; `portfolio.summarize_results`; not a five-seed conclusion |
| `figures/report_v2/epsilon/*`, `figures/sensitivity_details_v2/*` | `results/sensitivity/epsilon/summary_d84e9281f0b2b881/{per_seed,aggregate}.csv` | 60 configurations, 420 seed rows, 84 five-seed operating-point groups |
| `figures/report_v2/step_size/*` | `results/sensitivity/step_size/summary_33d5dc020f3c80b7/{per_seed,aggregate}.csv` | 60 configurations, 420 seed rows, 84 five-seed groups |
| `figures/report_v2/rho/*` | `results/sensitivity/rho/summary_45c95eccdd954118/{per_seed,aggregate}.csv` | 20 sweeps, 900 seed rows, 180 five-seed groups |
| `figures/report_v2/restarts/*` | `results/sensitivity/restarts/summary_5e7b4d35a246c4db/{per_seed,aggregate}.csv` | 20 sweeps, 180 seed rows, 36 five-seed groups |
| `figures/sensitivity_v2/*` | The matching sensitivity `per_seed.csv` above | Alternate figure set from `scripts/plot_sensitivity.py`; exact source per figure in manifest |
| `figures/architecture_v2/*`, `results/architecture_smallcnn_corrected_v2/figures/*` | `results/architecture_smallcnn_corrected_v2/{configurations.json,per_seed.csv,aggregate.csv,delta_per_seed.csv,delta_aggregate.csv}` | 20 SmallCNN + 20 reused ResNet-18 cohorts; 56 five-seed aggregate groups |
| `figures/uncertainty_achieved_v2/*`, `results/c_level/confidence_report/*` | `results/c_level/confidence/*/{config.json,batch*.pt}` → `confidence_report/{per_seed,aggregate,distributions}.csv` | 20 ResNet-18 cohorts, full test splits, 28 five-seed groups; saved hashes and calibration sources |
| `figures/gradient_diagnosis_v3/*`, `results/c_level/gradient_report_v3/*` | `results/c_level/gradients/*/{config.json,batch*.pt}` → `gradient_report_v3/{per_seed,aggregate,backend_batches}.csv` | 20 cohorts × six thresholds, 1,000 images/cohort, 24 five-seed groups; mixed backends |
| `figures/diagnostics_v2/*` | `results/diagnostics/{cifar10,svhn}_smallcnn_pgd10_lr_seed0/epochs.csv` | Five-epoch, seed-0 learning-rate pilots; not final trained-model results |
| `figures/training_v2/svhn_pilots/*` | Its `config.json` names six source run directories under `results/diagnostics/` | Five clean-model seeds at lr=0.01, one PGD-model seed at lr=0.01; held-out validation pilots |

Main-report selection: CIFAR-10 seed 0 uses `clean_resnet18_equal_compute.csv`
and `adv_resnet18_equal_compute.csv`; CIFAR-10 seeds 1–4 and SVHN clean seeds
0–4 use `{dataset}_resnet18_{method}_seed{seed}.csv`. SVHN PGD uses
`svhn_resnet18_pgd_seed{seed}_lr003.csv` and matching `_lr003.pt` checkpoints.
Original SVHN PGD files without that suffix and the older `*_attacks.csv` files
remain available but are not selected by the current main report.

`results/c_level_smoke/`, `c_level_pilot64/`, `c_level_fix_validation/`, old
report directories and `checkpoints/smallcnn_flat_corrected/` are retained
validation/history/reuse artifacts. Their figure sources are indexed too.
Config-only or partial report directories are not evidence of a finished report.
Older recovery reports selected fewer cohorts; their config source lists describe
that historical selection even though collection has since added more cohorts.
No full B/A-level advanced-training result is established by these pilots.

## Measurements and statistics

For accuracy and compute, first aggregate batch counts with example weighting
within each seed, then average seeds equally. Report mean and sample standard
deviation (`ddof=1`) over seeds 0–4. Do not pool batches or repeated budget labels
as independent seeds. Undefined/single-seed SDs remain undefined. C-level metrics
have metric-specific valid-seed counts and preserve undefined AUROCs/cosines.

Computational cost is the measured executed Conv2d/Linear forward MAC estimate,
normalized by a full PGD-20 reference for the same model and data. It excludes
backward work, threshold/cache handling, pooling/normalization and scoring
forwards. Use saved achieved MACs for comparisons, not requested budget labels or
unweighted layer counts. Gradient figures use **trace** forward MACs. Restart
costs are cumulative and can exceed 100%. Keep synchronized wall time separate.

## Unresolved reproducibility details

- Historical ResNet-18 checkpoints record 20 epochs, cohort identifiers and
  training seconds, but no complete training configuration (26 of 53 checkpoint
  files lack one). Learning rates, optimizer settings, training attack flags,
  data-loader details, device and numerical backend cannot all be independently
  recovered. The scripts and old documentation support a recipe, not proof.
- No saved main-CSV input hash, CLI, code revision or complete environment was
  found. All 220 sensitivity/architecture/C-level configs match the current
  checkpoint identity: 180 by size/mtime, 40 by saved SHA-256. Size/mtime is
  weaker evidence than a historical content digest.
- Current main-report loading retains 22 complete groups and omits six attack/
  budget groups: CIFAR-10 clean early/spiking at 75%; SVHN clean early at
  25/50/75%; SVHN PGD early at 75% (only two saved seed points). Missing separate
  points may reflect historical full-PGD/shared-point reuse. They were not filled
  from another experiment or assigned new measurements.
- The gradient audit records 1,734 deterministic and 186 legacy attack-batch
  conditions, plus four replay mismatches. Timing is not a uniform-backend
  benchmark. Some earlier archives predate explicit replay auditing. Consult
  the saved plot audit and `backend_batches.csv` rather than inferring backend
  flags from top-level configs alone.
- C-level configs omit worker/warm-up arguments; current defaults are two/one.
  Exact launch history, GPU contention, clocks and driver are unavailable. Seeds
  alone do not establish bitwise GPU repeatability. No flags were changed to
  resolve historical differences.
- A snapshot of current installed versions is available; complete historical
  environments are not. Dependency declarations disagree, and the C-level
  dependency file referenced by its old README is missing. See environment notes.
- Archived configuration paths and cache fingerprints assume this checkout's
  layout and checkpoint mtimes. Copying to another path can change cache IDs or
  invalidate reuse checks. Preserve files/metadata when transferring artifacts.
  No external backup or artifact store was located/created in this cleanup.
- Most figures have no original plotting command/source hash embedded. Their
  mappings follow current producer code and saved tables; exact old rendering
  revisions cannot be proved. Two legacy figure pairs (epsilon summary and SVHN
  learning-rate diagnosis) have inputs but an unverified exact producer command.
- The older sensitivity README says 21 threshold candidates; saved configs have
  **22**. The SmallCNN README's pending-stability statement predates the completed
  v2 artifacts. Saved configs/logs take precedence for this inventory; neither
  the old narrative nor experimental settings were rewritten.
- Upstream paper claims/images in the root README and project page have no
  verified local run/command lineage and are not local reported measurements.

See [cleanup.md](cleanup.md) for the changed/removed files and verification.
