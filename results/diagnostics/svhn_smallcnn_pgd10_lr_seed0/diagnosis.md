# SVHN SmallCNN PGD-10 learning-rate diagnosis

## Result

The recommended initial learning rate for a new SVHN SmallCNN PGD-10 run is
0.01. In the controlled five-epoch pilots, 0.1 and 0.03 collapsed to
constant majority-class predictions. Learning rates 0.01 and 0.003 produced
meaningful learning. The 0.01 pilot had the highest PGD-20 robust validation
accuracy at epoch 5.

| Learning rate | Clean validation | Robust validation, PGD-20 | Final training loss | Predicted classes | Largest prediction fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 18.92% | 18.92% | 2.2378 | 1 | 100.00% |
| 0.03 | 18.92% | 18.92% | 2.2369 | 1 | 100.00% |
| 0.01 | 69.83% | 34.59% | 1.8919 | 10 | 34.11% |
| 0.003 | 63.72% | 31.59% | 2.0106 | 10 | 39.28% |

These are single-seed pilot measurements. Across-seed uncertainty and
20-epoch convergence remain unmeasured.

## Controlled conditions

All four pilots used SmallCNN with 113,962 parameters, seed 0, batch size
128, two data workers, SGD with momentum 0.9 and weight decay 0.0005,
random-start PGD-10, epsilon 8/255, and step size 2/255. They ran for five
epochs of a cosine schedule whose horizon remained 20 epochs. Learning
rate was the only varying optimization parameter.

The reserved stratified validation split contains 7,326 original training
images, leaving 65,931 images for optimization. Its fixed split seed is
2026. Saved split hashes and initial-parameter hashes are identical across
the four runs. No test images were loaded for this selection experiment.
Validation uses unaugmented inputs, ordinary full-recomputation PGD-20,
one restart, and fixed validation attack streams. Clean-correct examples
must survive the attack to count as robust.

## Verified implementation behavior

- SVHN is converted from uint8 to float tensors by division by 255. There
  is no dataset mean/std normalization, matching the existing pipeline.
  The audit compared the actual tensor to the stored image and found
  zero scaling error. Observed input range was [0, 1].
- PGD initialization exactly matched a seeded uniform random start in the
  epsilon box, clipped to [0, 1]. The first PGD update matched the signed
  cross-entropy input gradient with step size 2/255 and projection.
- The maximum observed perturbation was 0.03137257695, within floating-point
  rounding of 8/255 = 0.03137254902. No substantive constraint violation
  was observed.
- All attack forwards used evaluation mode. Attack generation preserved
  model weights and BatchNorm buffers and did not accumulate parameter
  gradients.
- The outer optimization uses training mode and cross-entropy on logits.
  Fresh-model parameter gradient norm was 12.4714 and the measured SGD
  update norm at lr 0.003 was 0.0374144. Gradients were finite.
- Adversarial inputs are detached before a fresh outer forward. Model
  parameters retain their gradients. Zeroing gradients clears them.
- Per-epoch diagnostics confirmed correct BatchNorm modes and unchanged
  parameter gradients during attack generation. Final BatchNorm counters
  equalled 2,580, one update per optimization minibatch for five epochs.
- All four trials had finite gradients and measurable parameter updates.
  The collapsed trials still updated bias/other parameters. Those updates
  alone do not demonstrate feature learning.
- Every trial records training loss, global and feature gradient norms,
  update norms, train/validation prediction counts, clean and robust
  validation accuracy, executed forward MACs, and separate training and
  validation runtime.

## Cause and remaining uncertainty

Under the fixed pilot protocol, reducing the initial learning rate from
0.03 to 0.01 changed the outcome from majority-class collapse to multi-class
learning. This establishes a learning-rate effect for this seed and
architecture. The failed 0.1 checkpoint had entirely zero final features on
the inspected inputs. The 0.03 checkpoint retained a small amount of
activation but predicted the majority class for the full validation split.

The audit found correct projection, initialization, model modes, gradient
flow, parameter updates, and gradient clearing. The precise interaction
between update size, BatchNorm running statistics, and ReLU inactivity
has not been isolated by a separate mechanistic ablation.

## Runtime and forward cost

The lr 0.01 pilot measured 40.882 seconds of training and 7.815 seconds of
robust validation across five epochs. Linear projection gives 194.8 seconds,
approximately 3.25 minutes or 0.054 GPU-hours, for 20 epochs under the same
90/10 split with per-epoch robust validation. Five seeds project to about
16.2 minutes or 0.271 GPU-hours. Allow approximately 4-5 minutes per seed,
or 20-25 minutes for five seeds, including startup, saving, and variation.
These measurements are from an RTX 4070 and include diagnostic
instrumentation overhead.

Retraining on the full SVHN training split after fixing the hyperparameter
increases optimization data by 11.1%. The projected training-only duration
is approximately 182 seconds for 20 epochs. Final test scoring, loading,
and checkpointing add time. Final attack-comparison evaluation is additional.

## Manual corrected configuration

For a full run retaining the reserved validation split:

```bash
.venv/bin/python -u -m portfolio.advanced.train \
  --dataset svhn --arch smallcnn_flat --method pgd --seeds 0 \
  --epochs 20 --attack-steps 10 --epsilon 0.03137254901960784 \
  --step-size 0.00784313725490196 --lr 0.01 --batch-size 128 \
  --workers 2 --validation-steps 20 --validation-restarts 1 \
  --split-seed 2026 --device cuda:0 --output checkpoints/svhn_smallcnn_lr001_full
```

For final retraining on the full training split, matching the D-grade
ResNet-18 data protocol after hyperparameter selection:

```bash
.venv/bin/python -u -m portfolio.train \
  --dataset svhn --arch smallcnn_flat --method pgd --seed 0 \
  --epochs 20 --attack-steps 10 --epsilon 0.03137254901960784 \
  --step-size 0.00784313725490196 --lr 0.01 --batch-size 128 \
  --workers 2 --device cuda:0 --resume \
  --output checkpoints/smallcnn_flat_lr001/svhn_smallcnn_flat_pgd_seed0.pt
```

Both commands are prepared for manual execution. No full corrected run or
five-seed queue was launched. The previous queue remains inactive.
The original runner retains its original learning-rate defaults. Use the
corrected explicit command for the new SVHN run. CIFAR-10 needs its own
controlled validation pilot before selecting a revised learning rate.

## Files and reproducibility

- `attack_audit.json` contains projection, preprocessing, mode, and update checks.
- `epochs.csv` contains all 20 epoch records.
- `summary.csv` contains the four learning-rate outcomes and runtime projections.
- `prediction_distributions.csv` contains prediction counts by digit and population.
- `learning_rate_diagnosis.pdf/png` shows validation curves, loss, and feature gradients.
- `lr_*/svhn_smallcnn_flat_pgd_constant_seed0/` contains immutable epoch
  checkpoints, metric CSVs, split indices, configurations, and selected models.
- The execution log is `logs/svhn_smallcnn_lr_diagnosis.log`.
- The runner is `portfolio/advanced/lr_diagnosis.py`.
- The diagnostic cap and instrumentation are opt-in in
  `portfolio/advanced/train.py`. Twelve CPU regression tests passed.
- SHA256 and modification-time checks confirmed all four original
  SmallCNN seed-0 checkpoints were preserved.
