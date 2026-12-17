# Training health checks

Full mode now monitors the 40 main training jobs with `scripts/train_guard.py`.
It launches the existing trainer with exactly the planned optimizer, schedule,
seeds, dataset and attack settings. No training or evaluation implementation is
modified. A successful run still uses all 20 epochs and its final checkpoint.

The guard distinguishes these cases:

| Observation | Action |
| --- | --- |
| Training accuracy/loss are improving | Continue the fixed schedule |
| A plateau above the failure threshold | Record a warning and continue |
| Persistent plateau near the training majority-class baseline | Stop this training job and stop the full pipeline |
| Nonfinite loss or training accuracy at an epoch boundary | Stop this training job and the pipeline |
| Final weights/logits are nonfinite, predictions collapse to one class, or input gradients are zero/nonfinite | Preserve the final checkpoint and stop before any attack evaluation |

The low-learning rule has a ten-epoch grace period and a five-epoch consecutive
window. It flags a window only when **all** of the following hold:

- The best training accuracy in the window is at most the actual training-set
  majority-class baseline plus 0.02 (two percentage points).
- Loss has improved by at most 1% relative to the window's first epoch.
- Accuracy has improved by at most one percentage point relative to that epoch.

These fixed thresholds are conservative diagnostic heuristics, not proof that a
model is incapable of learning. A low but improving model continues. The actual
majority baseline matters for SVHN because its training classes are imbalanced.
The monitor reads the existing trainer's epoch log values, rounded to four
decimal places; it does not change the training loop to obtain these metrics.
For PGD training, the logged training accuracy describes the adversarial training
batch, as in the existing trainer. Test accuracy is recorded for reference and
never controls stopping, retries, learning rates or checkpoint selection.

After training, the guard reuses `portfolio.check_training.check_model` on a
fixed, balanced, unaugmented training probe of 16 examples per class (160 total).
The check runs on CPU and leaves the saved checkpoint untouched. Main training
cannot proceed to expensive evaluation after a failed health check. Capped smoke
models receive finite-weight/logit checks; their deliberately short training is
not used to judge convergence. The diagnostic learning-rate pilots retain their
existing exploratory protocol, including deliberately poor learning rates.

Each new checkpoint has sibling files:

- `.training_history.json`: recoverable epoch observations, warnings, command,
  policy and majority baseline, including partial training.
- `.training_history.csv`: completed epoch history for Pandas/Matplotlib.
- `.health.json`: passed/failed status, reason or probe diagnostics, policy and
  checkpoint hash on success.

The full run's `configuration.json` also records the policy. Historical models
and reports are not modified. Stopping a failed job terminates only the process
group launched for that job, leaving its completed checkpoints and latest
atomic `.pt.resume` progress file available. An interrupted unfinished epoch
may need repeating, as with the ordinary trainer. A surviving child trainer
blocks resume instead of launching a second job on the same files.

An ordinary user interruption remains resumable. A diagnosed training failure
is preserved and blocks automatic retry. Inspect the logs, training curves and
existing held-out learning-rate pilots before changing the protocol. Any revised
learning rate, attack or duration should have a fresh run identifier and be
applied consistently across the five seeds; do not discard unsuccessful seeds
or retune on test accuracy. The guard does not automatically repair convergence.

Adaptive learning-rate reduction or validation-based early stopping could be
added as a separately specified experiment. They would change the fixed
training protocol and checkpoint-selection policy, so this guard keeps the
existing cosine schedule and final-epoch selection.

The guard is protocol version 2. Earlier preflight directories remain preserved,
but their source/configuration identity differs. Start a fresh full-mode output:

```bash
.venv/bin/python scripts/run_project.py full --device cuda:0 --output reproductions/full_with_health_checks
```

Validation: nine guard tests cover normal plateaus, failing plateaus, improving
low accuracy, numerical failure, test-accuracy independence, preserving failed
checkpoints, blocking repeated failed attempts, and interrupted/completed resume.
Eight runner/compute and three output-protection tests also pass. Real capped
PGD training on CIFAR-10 and SVHN passed through the guard and completed resume
without changing artifacts. A read-only final check passed on a fully trained
historical SmallCNN checkpoint, whose content, size and modification time were
verified unchanged. These focused artifacts are in
`reproductions/training_guard_validation/`; the full guarded five-seed experiment
has not been run. The historical preservation/environment/statistics check passes.
