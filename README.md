# Reproducing and Evaluating Spiking-PGD Under Compute Constraints

This NTNU IDATG2208 portfolio (autumn 2026) compares Spiking-PGD with full
PGD-20 and compute-matched early-stopped PGD on CIFAR-10 and SVHN.

It adapts the [original implementation](https://github.com/chris-hzc/spiking_attack)
of [Fine-Grained Iterative Adversarial Attacks with Limited Computation Budget](https://arxiv.org/abs/2510.26981)
by Zhichao Hou, Weizhi Gao and Xiaorui Liu (ICLR 2026).

## Experimental scope

- Evaluate standard and adversarially trained ResNet-18 and SmallCNN models
  across five training seeds (0–4). Vary perturbation radius, step size,
  recomputation threshold and random restarts.
- Compare cached and exact gradients, maximum softmax probability and
  adversarial detection AUROC.
- Compare FGSM-RS, PGD-20 and Spiking-PGD training on SmallCNN, including
  training cost and robust overfitting.

## Installation

Run from the repository root on Linux or WSL2 with [uv](https://docs.astral.sh/uv/).
The full command below uses a CUDA-enabled PyTorch build.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-full.in
```

To use the submission ZIP's recorded package versions, append
`-c saved_results/main_study/environment_freeze.txt` to the install command.

## Reproduce the experiments

Use fresh output directories. Torchvision downloads missing datasets into `data/`.
Both threshold flags set the extension’s training and evaluation ρ to 0.012.
The analysis and training code is in [attack_analysis](portfolio/attack_analysis/)
and [adversarial_training](portfolio/adversarial_training/).

```bash
.venv/bin/python scripts/run_project.py full --include-training \
    --device cuda:0 \
    --output reproductions/main_study \
    --training-output reproductions/adversarial_training \
    --training-rho 0.012 \
    --evaluation-rho 0.012
```

To preview both plans without training or downloading data, replace
`--device cuda:0` with `--device cpu --plan-only` and choose separate output
directories. To resume an interrupted full run, repeat its command with `--resume`.

The NVIDIA GeForce RTX 4070 runs took **27.96 GPU-hours** in total
(25.3389 main study, 2.62138 extension). Estimated forward MACs count
convolution and linear work. Wall-clock time also includes backward passes,
cache handling and other overhead.

## Results and figures

The submission ZIP includes two sets of results. Fresh runs use the same
layout under `reproductions/` instead of `saved_results/`.

| Study | Summary table |
| --- | --- |
| Main | `saved_results/main_study/experiment/results/main/main_aggregate.csv` |
| Adversarial training | `saved_results/adversarial_training/reports/aggregate.csv` |

Regenerate the main comparison and sensitivity plots from saved tables without training.

```bash
.venv/bin/python scripts/full_reproduction_report.py figures \
    --input saved_results/main_study/experiment/results \
    --output reproductions/redrawn
```

## Testing

Run the automated CPU tests. The optional CUDA regression requires historical checkpoints.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s tests
```

For a short real-data smoke test, run the training extension on capped batches.

```bash
.venv/bin/python scripts/run_project.py adversarial-training --smoke --device cpu --workers 0 \
    --rho 0.012 --eval-rho 0.012 --output reproductions/training_smoke
```

## AI assistance and licence

OpenAI Codex assisted with documentation, repository cleanup, ZIP compatibility,
command and package renaming, plotting fixes and validation.
See [CITATION.cff](CITATION.cff) and the original
[MIT licence](LICENSE).
