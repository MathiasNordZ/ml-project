# Robustness and sensitivity experiments

For the Task 5 flatten-head SmallCNN experiment and the comparison against
saved ResNet-18 results, see [ARCHITECTURE.md](ARCHITECTURE.md). The
`smallcnn3` workflow below uses the earlier global-average-pooling model.

Run from the project root. All evaluations use the original CIFAR-10 and
standard SVHN checkpoints and the five revised SVHN PGD checkpoints
(`_lr003`). The attack threat model is untargeted \(\ell_\infty\), with
inputs in \([0,1]\).

| Experiment | Swept setting | Fixed settings | Configurations |
| --- | --- | --- | ---: |
| `epsilon` | \(\epsilon=4,8,16\) divided by 255 | Step size \(2/255\), requested compute 25%, 50%, 75% | 60 |
| `step_size` | Step size \(1,2,4\) divided by 255 | \(\epsilon=8/255\), requested compute 25%, 50%, 75% | 60 |
| `rho` | All 21 existing threshold candidates, including zero | \(\epsilon=8/255\), step size \(2/255\) | 20 sweeps |
| `restarts` | Cumulative results after 1, 3, and 5 starts | \(\epsilon=8/255\), step size \(2/255\), requested compute 25% per start | 20 sweeps |
| `architecture` | ResNet-18 and the 32/64/128 three-convolution CNN | \(\epsilon=8/255\), step size \(2/255\), requested compute 25%, 50%, 75% | 40 |

Every row crosses two datasets, two training methods (standard and PGD-10),
and seeds 0--4. The architecture experiment needs 20 new SmallCNN
checkpoints. Its default evaluation holds the attack settings fixed. The
training recipe matches the corresponding ResNet-18 cohort: SGD, cosine
decay, 20 epochs, batch size 128, and initial learning rate 0.1 except for
SVHN PGD training, which uses 0.03.

## Measurements

The epsilon and step-size settings each recalibrate on four unaugmented
training batches from the corresponding dataset. Budgets that select the
same threshold share the same test attack runs. The threshold sweep evaluates
every threshold directly, including a timed Spiking-PGD run at zero.
Full PGD-20 runs once per batch and restart, and its result is also used
when the matched baseline needs all 20 iterations.

An image counts as robust at restart count \(k\) if every one of its first
\(k\) scored adversarial examples is classified correctly. All attacks use
the same random initialization within a batch and restart, and separate
restarts use separate streams. Spiking-PGD clears the cache between runs.
Every adversarial result is scored with a fresh forward on the plain
evaluation model.

Absolute forward MACs estimate Conv2d and Linear work for attack generation.
The compute fraction uses a single full PGD-20 run as its denominator, so
five full-PGD restarts cost 5.0. The gap sums absolute per-restart matching
errors, after rounding the early-stop iteration count. Layer recomputation
is a batch-level frequency per named wrapped layer, including the first
iteration. CUDA attack timings synchronize before and after generation
and exclude calibration, data loading, and the final scoring pass.

Each experiment writes per-batch CSVs and configuration JSON files under
its own directory. A CSV is published atomically when the configuration
finishes. Rerun the same command to skip completed configurations and
restart any interrupted configuration from its first batch. Use one runner
at a time on the same GPU. The generated summary directory contains
`per_seed.csv` and `aggregate.csv`. Accuracy and compute are weighted
by example count within seed, then aggregate means and sample standard
deviations are computed across seeds. A single-seed smoke run leaves the
sample standard deviation blank.

## Smoke tests

```bash
smoke_dir=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for experiment in epsilon step_size rho restarts; do
  .venv/bin/python -m portfolio.sensitivity "$experiment" \
    --device cpu --seeds 0 --batch-size 2 --workers 0 --max-batches 1 \
    --calibration-batches 1 --rho-candidates 0,0.012,0.03 \
    --output-dir "$smoke_dir/results" || break
done
```

Rerun the same command with the same output directory and verify the
completed configuration messages. For the architecture smoke test, keep
the same shell and run:

```bash
ln -s "$PWD"/checkpoints/*_resnet18_*_seed0*.pt "$smoke_dir/"
for dataset in cifar10 svhn; do
  for method in clean pgd; do
    .venv/bin/python -m portfolio.train \
      --arch smallcnn3 --dataset "$dataset" --method "$method" --seed 0 \
      --epochs 1 --max-train-batches 1 --max-eval-batches 1 --attack-steps 2 \
      --device cpu --workers 0 --batch-size 2 \
      --output "$smoke_dir/${dataset}_smallcnn3_${method}_seed0.pt" || break 2
  done
done
.venv/bin/python -m portfolio.sensitivity architecture \
  --device cpu --seeds 0 --batch-size 2 --workers 0 --max-batches 1 \
  --calibration-batches 1 --rho-candidates 0,0.012,0.03 \
  --checkpoint-dir "$smoke_dir" --output-dir "$smoke_dir/results"
```

Repeat a capped smoke command with `--device cuda:0` on the GPU that will
run the experiments. Check the resulting configuration JSON for the device
and GPU name. CPU timings are for smoke-test validation.

## Commands after review

```bash
for experiment in epsilon step_size rho restarts; do
  .venv/bin/python -u -m portfolio.sensitivity "$experiment" \
    --device cuda:0 || break
done
```

Train the 20 SmallCNN checkpoints before running the architecture comparison.
The training loop skips existing checkpoints and moves completed checkpoints
into their final names.

```bash
for dataset in cifar10 svhn; do
  for method in clean pgd; do
    lr=0.1
    if [[ "$dataset" == svhn && "$method" == pgd ]]; then
      lr=0.03
    fi
    for seed in 0 1 2 3 4; do
      checkpoint="checkpoints/${dataset}_smallcnn3_${method}_seed${seed}.pt"
      [[ ! -s "$checkpoint" ]] || continue
      .venv/bin/python -u -m portfolio.train \
        --arch smallcnn3 --dataset "$dataset" --method "$method" --seed "$seed" \
        --epochs 20 --attack-steps 10 --lr "$lr" --device cuda:0 \
        --output "$checkpoint.partial" || break 3
      mv -- "$checkpoint.partial" "$checkpoint" || break 3
    done
  done
done
.venv/bin/python -u -m portfolio.sensitivity architecture --device cuda:0
```
