# Task 5 · SmallCNN architecture sensitivity

Run these commands from the repository root using Bash and the project’s Python environment. The dependency list in `requirements.txt` includes Pandas and Matplotlib. The commands assume the cached CIFAR-10 and SVHN datasets in `data/`.

## Model and protocol

Use `--arch smallcnn_flat`. The three convolution blocks each use a bias-free 3×3 convolution, batch normalization, ReLU, and 2×2 max pooling. Channel counts are 32, 64, and 128. The final 128×4×4 feature map feeds a 2,048-to-10 linear classifier. The model has 113,962 trainable parameters. Its own checkpoint identifier preserves compatibility with `resnet18`, `smallcnn`, and `smallcnn3`.

Training reuses the repository’s ResNet-18 pipeline. Both datasets use their standard training and test splits and inputs in [0, 1]. CIFAR-10 training uses random crop and horizontal flip, while SVHN uses tensor conversion only. Training uses SGD with momentum 0.9, weight decay 0.0005, cosine decay, 20 epochs, batch size 128, and seeds 0–4. Clean training uses learning rate 0.1 for CIFAR-10 and 0.01 for SVHN. The SVHN clean rate was lowered after seed 1 collapsed at 0.1. Corrected PGD-10 training uses learning rate 0.01 on both datasets, selected using separate seed-0 validation pilots. The original CIFAR-10 rate 0.1 and SVHN rate 0.03 produced collapsed SmallCNN models. Record this architecture-specific learning-rate adjustment in the report. PGD-10 retains ε = 8/255 and step size 2/255. Historical ResNet-18 checkpoint metadata confirms 20 epochs but omits some settings, so matching also relies on the saved scripts and documentation.

The attack code and evaluators are reused directly. SmallCNN uses the existing recursive Conv2d/Linear wrapper, activation caches, and convolutional input-gradient and linear matrix-multiply surrogate backward paths. The focused evaluation reuses the full-test ResNet-18 records at ε = 8/255 and step size 2/255 from the epsilon sweep. SmallCNN follows the same test order, batch size, attack seeds, four unaugmented training calibration batches, and 25%, 50%, and 75% target budgets. The Full PGD-20 reference is 100% for each architecture. Thresholds are selected independently for each SmallCNN checkpoint. The SmallCNN grid includes higher thresholds to allow stronger recomputation savings and can be overridden with `--rho-candidates`. Early-stopped PGD is matched per test batch using integer step counts.

## CPU smoke test

This trains on one batch per configuration and scores one test batch per configuration and architecture. A capped run evaluates both architectures locally. It uses the saved ResNet-18 checkpoints, including the revised SVHN PGD checkpoint, and creates only temporary outputs.

```bash
SMOKE_DIR=$(mktemp -d)
for dataset in cifar10 svhn; do
  for method in clean pgd; do
    lr=0.1
    if [[ "$method" == pgd || "$dataset" == svhn ]]; then lr=0.01; fi
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.train \
      --arch smallcnn_flat --dataset "$dataset" --method "$method" --lr "$lr" \
      --seed 0 --epochs 1 --attack-steps 2 --device cpu --workers 0 --batch-size 2 \
      --max-train-batches 1 --max-eval-batches 1 --resume \
      --output "$SMOKE_DIR/checkpoints/${dataset}_smallcnn_flat_${method}_seed0.pt" || break 2
  done
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m portfolio.architecture \
  --run-dir "$SMOKE_DIR/report" evaluate --checkpoints "$SMOKE_DIR/checkpoints" \
  --device cpu --workers 0 --seeds 0 --batch-size 2 --max-batches 1 \
  --calibration-batches 1 --rho-candidates 0,0.03,1
.venv/bin/python -m portfolio.architecture --run-dir "$SMOKE_DIR/report" report
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

## Benchmark one training epoch

Run on the target GPU once the active experiments finish. Each command times a full epoch and prints its projection for the requested 20 epochs. The last line sums the projections for five seeds of all four configurations. The estimate covers training epochs, including adversarial-example generation during training. Validation, checkpoint I/O, and attack evaluation add time.

```bash
benchmark_log=$(mktemp)
(
  set -e
  for dataset in cifar10 svhn; do
    for method in clean pgd; do
      lr=0.1
      if [[ "$method" == pgd || "$dataset" == svhn ]]; then lr=0.01; fi
      .venv/bin/python -u -m portfolio.train --arch smallcnn_flat \
        --dataset "$dataset" --method "$method" --seed 0 --epochs 20 \
        --batch-size 128 --lr "$lr" --attack-steps 10 --device cuda:0 --benchmark
    done
  done
) > "$benchmark_log" && awk -F 'projected_gpu_hours=' '
  NF == 2 { print $0; total += $2; runs++ }
  END { if (runs == 4) printf "Projected GPU-hours for five seeds: %.2f\n", 5 * total }
' "$benchmark_log"
```

## One-command corrected experiment

Run the complete experiment manually with:

```bash
bash scripts/run_smallcnn_architecture.sh
```

The default stage is `all`. It trains both datasets and both training types
for seeds 0–4, evaluates all checkpoints with PGD-20 and the matched attacks,
and produces the aggregate tables and figures. To inspect every command first:

```bash
DRY_RUN=1 bash scripts/run_smallcnn_architecture.sh
```

Individual stages remain available:

```bash
bash scripts/run_smallcnn_architecture.sh train
bash scripts/run_smallcnn_architecture.sh evaluate
bash scripts/run_smallcnn_architecture.sh report
```

Corrected checkpoints go under `checkpoints/smallcnn_flat_corrected_v2/`.
The runner checks completed checkpoints from `checkpoints/smallcnn_flat_corrected/`
for reuse, with `checkpoints/smallcnn_flat/` as a clean-model fallback.
The shared trainer reuses a checkpoint only when its saved training configuration
matches. A changed learning rate starts a new model in the new directory.
The original completed and failed checkpoints remain in their original locations.
Both compatible clean and adversarial models can be reused.

Every trained or reused checkpoint passes a CPU check on a fixed unaugmented
training minibatch. A model that predicts only one class or has invalid input
gradients stops the pipeline before additional seeds or attack evaluation.
This check detects the observed collapse and provides a health record beside
the checkpoint. It does not establish final robust accuracy.

Rerunning resumes the last completed epoch and skips compatible completed
models. Keep one writer per checkpoint. Change `SMALLCNN_CHECKPOINT_DIR` and
`SMALLCNN_RUN_DIR` when changing the protocol. `CIFAR10_PGD_LR` and
`SVHN_PGD_LR` override the adversarial learning rates. `SVHN_CLEAN_LR` overrides the SVHN clean learning rate. `SMALLCNN_REUSE_DIR` chooses the source directory for compatible completed models. Incompatible
existing checkpoints cause a configuration error.

Adversarial learning rates were selected from five-epoch, seed-0 pilots.
The SVHN clean rate was checked with five-epoch pilots across seeds 0–4
after seed 1 collapsed at 0.1. All pilots used a held-out 10% validation split
and the original 20-epoch cosine horizon.
The final runner retrains on the full training split after fixing the rates,
matching the original ResNet-18 data protocol. Full 20-epoch stability across
all five seeds remains to be measured.

## Evaluate, aggregate, and plot

All portfolio plot generators share the visual settings from
`scripts/plot_sensitivity.py` through `portfolio/plot_style.py`. This
includes the serif fonts, attack colors and markers, panel labels, grids,
top legends, footer placement, error bars, and PDF/300-dpi PNG exports.
The statistical summaries and experiment data retain their original definitions.

To regenerate saved figures on CPU:

```bash
.venv/bin/python -m portfolio.plot_report --output-dir figures/report_v2
.venv/bin/python -m portfolio.plot_architecture
.venv/bin/python -m portfolio.advanced.plot_diagnosis
```

Detailed sensitivity figures use `portfolio.plot_sensitivity` and training
histories use `portfolio.advanced.plot_training`, with the same shared visuals.

```bash
bash scripts/run_smallcnn_architecture.sh evaluate
bash scripts/run_smallcnn_architecture.sh report
```

The corrected runner uses `results/architecture_smallcnn_corrected_v2/`. Evaluation writes `configurations.json` and per-batch CSV/JSON pairs in `batches/`. It skips completed configurations on rerun and keeps the original ResNet-18 batch files in place. Set `SMALLCNN_RUN_DIR` to use another result directory for both runner stages. Use `evaluate --help` for seed, dataset, method, checkpoint, and reference path options.

The report writes `per_seed.csv`, `aggregate.csv`, `delta_per_seed.csv`, `delta_aggregate.csv`, and PDF/PNG versions of `robust_accuracy_vs_compute`, `delta_robust_accuracy`, and `attack_runtime` under `figures/`. CSVs report accuracy, success rate, mean iterations per example, target and achieved compute, thresholds, estimated forward MACs, wall-clock attack time, training seconds, training GPU hours where recorded, and parameter counts. The positive direction of `delta_ra` favors Spiking-PGD. It is computed within seed from the paired early-stopped PGD and Spiking-PGD results. The tables also retain the achieved-compute difference and the mean absolute matching gap. The aggregate tables use sample standard deviations across seeds.

Estimated forward MACs count executed Conv2d and Linear forwards using observed recomputation decisions and layer shapes. The estimate excludes backward passes, pooling, normalization, and cache handling. Attack time measures adversarial-example generation and CUDA synchronization across the scored split. It excludes calibration and final scoring. The runtime figure requires matching evaluation device type, GPU model, PyTorch version, and worker count across runs. The saved reference used an RTX 4070 with PyTorch 2.15.0+cu132. GPU contention, warm-up, and clock state can still affect historical runtime comparisons. Historical ResNet-18 GPU hours are blank because training device metadata is unavailable. Attack success rate follows the repository definition, one minus robust accuracy on all scored samples.
