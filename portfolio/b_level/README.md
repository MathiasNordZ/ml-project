# Task 5 B — adversarial training on SmallCNN

This extension compares clean accuracy, robustness, training cost and late-epoch behavior on CIFAR-10 and SVHN. Only the B and combined entry points call it. No historical checkpoint or report input is needed. A completed B run supplies the evidence for the assignment. Smoke and benchmark scores have no scientific interpretation.

## Run from the Linux project root

Use the existing environment or follow [full reproduction setup](../../docs/reproducibility/full-experiments.md) with a CUDA-enabled PyTorch build, the existing `requirements-full.in` packages and a Git checkout. Keep data and outputs on persistent storage supporting hard links, atomic rename and advisory locking. The trainer needs a single GPU. A CPU smoke test is possible with `--device cpu --workers 0`. Torchvision may download absent data. Pass `--data-dir /path/to/data` to reuse a cache.

```bash
source .venv/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python scripts/run_project.py b --plan-only --output reproductions/b_plan
python scripts/run_project.py b --calibrate --device cuda:0
python scripts/run_project.py b --smoke --device cuda:0
python scripts/run_project.py b --benchmark --device cuda:0
python scripts/run_project.py b --seeds 0 --output reproductions/b_seed0 --device cuda:0
python scripts/run_project.py b --seeds 0 1 2 3 4 --device cuda:0
python scripts/run_project.py b-report
```

The default `b` command runs all five seeds under `reproductions/b_level_v1`. Smoke, calibration and benchmark have separate suffixes. A nonstandard full protocol or seed subset automatically gets a configuration suffix. Prefer explicit `--output` for variants and pass that directory to `b-report`. Choose a direct child of `reproductions/` or an empty external directory. A plan-only directory can be continued by dropping `--plan-only`. Only identical configurations may resume.

For sequential reproduction use a fresh E–C directory. Its B sibling defaults to the same name with `_b` appended. The commands below are alternatives.

```bash
python scripts/run_project.py full --include-b --device cuda:0 --output reproductions/ec_new
python scripts/run_project.py full --include-b --device cuda:0 --output reproductions/ec_alt --b-output reproductions/b_alt --b-rho .012 --b-eval-rho .012
```

Combined mode forwards `--plan-only`, `--smoke-only`, device, workers and data directory appropriately. Use `--resume` with the original E–C output to resume both, or resume B directly if E–C finished. Existing full mode checks hashes of all Python sources. To resume a historical E–C run with its original source inventory, use its exact checkout. New B sources and the dispatcher change the inventory. The original experiment plans, commands and settings are unchanged.

## Protocol

* The Cartesian product contains two datasets, three methods and five paired training seeds (0–4). Each run initializes a fresh `smallcnn_flat` wrapped by `SpikingModel` with BN folding disabled. Hashes verify paired initial parameters and a common stratified split of each official training set (10% validation, split seed 2026). Training/validation sizes are 45,000/5,000 and 65,931/7,326.
* `portfolio.advanced.train.run` supplies the loop, SGD (momentum 0.9, weight decay 0.0005), cosine schedule, shuffled loaders, validation, early stopping and epoch recovery. Batch size is 128. The explicit initial learning rate 0.01 overrides the trainer CLI defaults. In the saved five-epoch PGD-10 seed-0 diagnostics, 0.1 collapsed on both datasets and 0.03 collapsed on SVHN. At 0.01 final robust validation was 27.64% and 34.59% respectively. These are prior pilots.
* CIFAR-10 keeps the existing padded crop (4 pixels) and horizontal flip. SVHN gets a random 32-pixel crop with 2 pixels of zero padding and no flipping. The single-process B driver temporarily binds the trainer's dataset factory and checkpoint writer during each call and restores them on exit. These bindings supply SVHN augmentation and post-save health checks. Validation, calibration and testing use plain tensors in [0,1].
* All training attacks start uniformly in the L-infinity ball with radius 8/255 and clip into the image domain. FGSM-RS takes one 8/255 step. PGD and Spiking-PGD use 20 steps of 2/255. Attacks run in evaluation mode. Ordinary training forwards update BN. Use `--attack-steps` for Spiking training only, `--rho` for its initial threshold and `--rho-schedule constant` (default) or `exponential` (existing decay 5).
* Each of 20 epochs is validated with one ordinary PGD-20 start (seed 17000 plus batch index). Selection uses the earliest highest robust validation accuracy. Patience defaults to zero, which disables early stopping. A separate `--patience 3` run stops after three non-improving epochs. The gap is best minus last robust validation accuracy within each seed. A zero gap is possible. A positive selected maximum alone does not establish sustained overfitting. Examine the trajectories and individual gaps. Early-stopped curves summarize only seeds reaching each epoch.
* The final test set has 10,000 or 26,032 examples in original order, including the partial last batch. Identical best/final model tensors share one evaluation. Each clean and attacked condition counts each example once. Both attacks use one matched random start (48000 plus batch index), 20 iterations, 8/255 radius and 2/255 step. The fixed evaluation threshold `--eval-rho` defaults to 0.02 for every model. Changing training rho alone leaves this fixed. The existing attacks clear caches. The B scorer explicitly disables spiking and resets state, checks finite logits, tests clean consistency on the first batch, and checks pixel bounds and perturbations (1e-6 tolerance). Robust accuracy is the fraction of **all** examples correct both clean and after the named attack, consistent with validation. No test result influences training, selection or calibration.

## Choosing a threshold before training

Both datasets are probed before any full jobs. `--calibrate` stops after the probes. A disposable seed-0 model receives four FGSM-RS updates on the first unaugmented training batch. The same training batch compares cross-entropy at a matched random start, after dense PGD, and after Spiking-PGD. The probe flags ≥98% computation, initial-pass-only reuse, no loss increase or less than 10% of the dense loss increase. Warnings preserve the requested settings. They do not silently retune or halt an unattended run.

**The default 0.02 warrants caution.** On the local RTX 4070 it executed only the initial forward on both probes (5% of PGD-20 MACs). Further steps can still use surrogate gradients. A training-only alternative at 0.012 executed about 30% on CIFAR-10 and 45% on SVHN. These are small warm-up diagnostics. Relative activation changes, the entire batch and the trained weights affect reuse. A fixed threshold does not guarantee a common budget or attack strength. Freeze the choice before examining any test outcomes. Dense PGD-20 remains the reference.

```bash
python scripts/run_project.py b --calibrate --rho .012 --output reproductions/probe012
python scripts/run_project.py b --rho .012 --eval-rho .012 --output reproductions/b012 --device cuda:0
python scripts/run_project.py b-report --output reproductions/b012
```

## Measurements and outputs

* `configuration.json`, `plan.json`, `environment_freeze.txt`, `git_*.txt`, `commands.txt`, `data_hashes.json` and `state/` capture the protocol, versions, GPU, source and input hashes, attempts, checkpoint receipts and evaluation roles. Keep these together.
* `checkpoints/` preserves the split, epoch CSVs, all epoch states (including optimizer, RNGs and loader generator), and the plain best model in `selected.pt`. The last numbered epoch is the final checkpoint. Evaluation reloads the corresponding wrapped epoch files and checks the selected weights against the ordinary export.
* `raw/` contains calibration, training history and test records. `reports/epochs.csv` adds the actual pre-update learning rate and attack MACs. The trainer records rho for every method, but only Spiking uses it. `reports/curves.csv`, `per_seed.csv`, `aggregate.csv` and `summary.tex` supply seed-level and aggregate results. CSV accuracies and gaps are fractions. LaTeX shows percentages, percentage points and means with 95% interval half-widths when available. PMAC denotes 10^15 MACs. `figures/` contains accuracy at the selected checkpoint, costs, validation trajectories and checkpoint comparisons as PDF/PNG pairs.
* The C-level aggregator computes means, sample SD and two-sided Student t intervals with n−1 degrees of freedom over independent training seeds. Single-seed SD and intervals remain missing. Ratios of training time and total training MACs to PGD training, and test differences against PGD training, are computed within dataset and seed before aggregation. Small samples and shared splits limit inference. The intervals measure seed variability. No image, batch or epoch is a replicate.
* Executed convolution and linear forward MACs use the existing counters. One dense SmallCNN forward is 10,342,400 MACs per image. Total training includes attack generation and one dense update forward. Subtract the latter for attack MACs and divide by dense work at the same iteration count for achieved fraction. Validation accounts separately for clean, 20 attack and one scoring forward. Test attack counts exclude scoring. Backward work, surrogate gradients, comparisons, memory transfers and caching overhead are outside MACs. Lower forward work can take longer.
* Training, validation and evaluation seconds use synchronized wall time. `timings.csv` and `compute_report.md` track single-GPU allocation across timed calibration, training and evaluation attempts including failures and checkpoint I/O. CPU reporting, initial dataset checks and unknown interruption intervals are excluded. Recorded hours are a lower bound on rental time.
* Smoke runs one batch per phase for two epochs on all six combinations, then re-enters the pipeline and checks no additional attempts were needed. Benchmark uses 16 training and six validation/test batches per phase for two epochs. `estimate.csv` and `estimate.md` extrapolate wall seconds per batch to full batch counts, five seeds and two evaluations per run. Startup costs, changing reuse, machine load and shared best/final evaluations can shift actual runtime. Allow about 1 GiB for B outputs plus the dataset cache and environment.

## Recovery and checks

Reissue the exact command. A directory lock prevents concurrent writers. A completed job must pass hash checks. The trainer resumes from the last complete epoch. An interrupted evaluation restarts that checkpoint from the beginning. Reports require every planned job. `b-report` reads raw results and metadata on CPU and atomically replaces derived files. It requires neither data loaders nor checkpoints.

Inspect `logs/`, `state/attempt*` and `timings.csv` after a failure. Nonfinite histories, weights or momentum, inconsistent counters, changed inputs and corrupt artifacts stop execution. The existing guard flags persistent near-majority plateaus after a ten-epoch grace period. Best and final full checkpoints also undergo the training-probe constant-class and input-gradient checks. Capped runs skip convergence checks. A flagged checkpoint is retained. Resolve transient failures and rerun, or retain the failed directory and use a new output for changed settings or unrecoverable corruption. No seed is silently replaced. CUDA kernels and cross-machine timing need not be bitwise reproducible.

```bash
python -m unittest discover -s tests -p test_b_level.py
python -m unittest discover -s tests
```
