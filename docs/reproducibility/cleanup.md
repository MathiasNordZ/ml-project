# Cleanup changes and checks

Completed on 2026-12-13. No training, attack generation, data download,
package installation, GPU regression or expensive experiment was run.
The later submission workflow regenerated figures in a fresh output directory.
Retained experiment scripts, parameters, seeds, preprocessing, dependency
versions, checkpoints, result tables and figures were preserved. Additional
user-requested removals following the code-usage audit are listed below.

## Changed existing files

| File | Change and reason |
| --- | --- |
| `README.md` | Add a short entry to the local course guide and provenance; identify the remaining paper material as upstream |
| `portfolio/README.md` | Link the current five-seed inventory, identify the initial CIFAR-10 commands as historical, and correct the repository-root working-directory instruction |
| `.gitignore` | Explicitly ignore `.venv/`; existing artifact exclusions and dependency declarations are unchanged |

## Added files

| File | Purpose |
| --- | --- |
| `docs/reproducibility/README.md` | Code map, report lineage, measured-cost/statistical definitions and unresolved details |
| `docs/reproducibility/initial-state.md` | Starting commit, user's pre-existing Git state, artifact counts and snapshot method |
| `docs/reproducibility/environment.md` | Existing interpreter/package versions, saved hardware evidence and environment gaps |
| `docs/reproducibility/commands.md` | Training, evaluation, aggregation and safe figure-rendering recipes, with evidence limits |
| `docs/reproducibility/baseline.tsv` | 171 compact file/directory hash records covering 46,521 original files |
| `docs/reproducibility/inputs.tsv` | 64 individually hashed dataset/checkpoint inputs, including saved training metadata availability |
| `docs/reproducibility/runs.tsv` | 262 run-to-result/config/checkpoint/command mappings |
| `docs/reproducibility/figures.tsv` | 197 local PDF/PNG pairs linked to saved inputs and producer evidence |
| `docs/reproducibility/cleanup.md` | This change record and validation scope |
| `scripts/verify_snapshot.py` | Small, read-only standard-library checker for original experiment files, inputs, dependencies and source |

Following the submission-deliverable discussion, the following files were added
without modifying training or evaluation scripts:

| File | Purpose |
| --- | --- |
| `scripts/run_project.py` | One-command saved-results checks and report-figure rebuild into a fresh directory |
| `scripts/compute_report.py` | Read checkpoint metadata on CPU and report known GPU hours separately from unknown-device training time |
| `scripts/verify_statistics.py` | Repeatable checks of five-seed coverage and saved means/sample SDs/metric counts |
| `tests/test_project_runner.py` | Verify that original directories, existing outputs and symlink redirects cannot be used as output destinations |
| `docs/reproducibility/environment.tsv` | Machine-readable snapshot of the unchanged installed versions/build |
| `docs/reproducibility/submission.md` | One-command usage, required artifacts and remaining full-retraining limitations |

The READMEs link this workflow. `.gitignore` also excludes the new
`reproductions/` output directory. Existing dependency manifests remain intact.

## Removed files

Initially removed `--dataset`, `--epochs`, `--epsilon`, and `--output` in the repository root.
All four were tracked zero-byte files with Git's empty-blob ID; searches and
source inspection found no file-path consumers. They contain no experimental
information. Their original hashes remain in the snapshot. They can also be
recovered from the starting commit.

After the read-only code-usage audit, the user explicitly requested four more
removals:

| File | Reason |
| --- | --- |
| `models/utils.py` | Empty placeholder; no import consumers found |
| `scripts/train_clean.sh` | Empty placeholder; no launcher references found |
| `scripts/train_adversarial.sh` | Empty placeholder; no launcher references found |
| `scripts/queue_smallcnn_architecture.py` | Optional wait-and-launch helper, explicitly requested for removal; the direct SmallCNN runner remains available |

Their original hashes remain in `baseline.tsv`. The checker explicitly confirms
these four sources are absent rather than reporting them as accidental loss.

No experiment directories were moved or renamed. Old/revised runs, smoke tests,
partially written reports, diagnostic pilots, duplicate-looking checkpoints,
logs, cached datasets and upstream assets were retained because their provenance
or references matter. The user's pre-existing `AM AGENTS.md` change is preserved
and is not part of this cleanup. Nothing was staged or committed.

## Validation performed

- `.venv/bin/python -B scripts/verify_snapshot.py` passed: **46,487** retained original
  experiment, input, Python/shell source and dependency files match their SHA-256,
  sizes and counts. It also confirms the four authorized source removals.
  Another 30 original files in the initial snapshot are
  documentation, upstream assets, ignore/instruction files and empty placeholders
  outside this checker's selected scope. Git diff confirms the intended edits.
- All other original files retained size and mtime; the user's `AGENTS.md` also
  retained its original content hash. All 220 evaluation configurations match
  checkpoint identity: 180 saved size/mtime checks and 40 historical SHA-256 checks.
- All 262 manifest result/checkpoint paths, all 197 PDF/PNG pairs, saved calibration
  source paths and indexed figure input paths exist. Reconstructed run option
  names were checked against the current CLI source without executing entry points.
- Read-only Pandas checks validated 9,640 saved mean, sample-SD and metric-count
  values against the corresponding per-seed tables, across all four sensitivity
  summaries, the corrected architecture summary, confidence and gradient reports.
  Each operating point has distinct seeds 0–4. Undefined metrics remain undefined.
- Existing `portfolio.report_data` readers accepted the saved sensitivity summaries
  and found 22 complete main-report groups, exposing the six omitted groups
  described in the guide. No missing group was filled or result changed.
- `git diff --check` passed. Documentation links and manifest visibility under
  the existing ignore rules were checked.
- The submission command `.venv/bin/python -B scripts/run_project.py` completed
  all 16 rendering/compute steps into a fresh ignored `reproductions/` directory,
  producing all 48 top-level report figure pairs. Confidence and gradient plotted
  statistics and training-history tables match the original tables at tolerance
  1e-12. Three output-directory protection tests passed. No training, attacks,
  package installs or GPU experiments were launched.

Validation establishes preservation and table consistency. It does not prove
that historical training settings, unavailable CLI invocations, old plotting
revisions or GPU runtime conditions can be recreated. The detailed limits are
listed in the guide. The complete ML/CUDA suite was not run; validation used the
output-preservation tests and a real saved-results report rebuild. The full suite
includes real-checkpoint GPU work.
