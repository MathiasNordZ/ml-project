# Reproducing and Evaluating Spiking-PGD Under Compute Constraints

This NTNU IDATG2208 portfolio (autumn 2026) compares Spiking-PGD with full
PGD-20 and compute-matched early-stopped PGD on CIFAR-10 and SVHN.

It adapts the [original implementation](https://github.com/chris-hzc/spiking_attack)
of [Fine-Grained Iterative Adversarial Attacks with Limited Computation Budget](https://arxiv.org/abs/2510.26981)
by Zhichao Hou, Weizhi Gao and Xiaorui Liu (ICLR 2026).

The **GitHub repository** contains the code and tests for fresh experiments.
The **submission ZIP** also contains `saved_results/` for CPU-only reporting.
The [models](models/) and [spiking layers](spiking/) support the
[portfolio experiments](portfolio/). The [scripts](scripts/) run the studies
and rebuild reports.

## Experimental scope

- Compare standard and adversarially trained ResNet-18 and SmallCNN models
  across five independent training seeds (0–4). The reference attack uses
  PGD-20 with L∞ radius 8/255 and step size 2/255. Vary radius, step size,
  recomputation threshold and random restarts.
- Compare cached and exact input gradients at identical inputs. Study maximum
  softmax probability and adversarial detection AUROC.
- Compare FGSM-RS, PGD-20 and Spiking-PGD training on SmallCNN, including
  training cost and robust overfitting.

**Accuracy.** The main study counts correct predictions after attack. With
multiple starts, an image must remain correct after every start. The training
comparison requires both clean and attacked predictions to be correct. Both
studies divide by all evaluated examples.

**Uncertainty.** Main, architecture, confidence and gradient plots show sample
standard deviations across seeds. Sensitivity error bars also show sample SD,
except for the paired accuracy differences in the radius sweep. Those differences
and the adversarial training summary use two-sided 95% Student t confidence
intervals across seeds.

## Installation

Run from the project root on Linux or WSL2 with [uv](https://docs.astral.sh/uv/).
For the ZIP, append `-c saved_results/main_study/environment_freeze.txt` to
the install command to use the recorded package versions.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-full.in
```

## Reproduce the experiments from scratch

**Recommended command for both studies.** Use a CUDA-enabled PyTorch build
and fresh output directories. Torchvision downloads missing datasets to `data/`.
The two threshold flags fix training and evaluation ρ at 0.012 for the extension.

```bash
.venv/bin/python scripts/run_project.py full --include-training \
    --device cuda:0 \
    --output reproductions/main_study \
    --training-output reproductions/adversarial_training \
    --training-rho 0.012 \
    --evaluation-rho 0.012
```

To preview the plans without training or downloads, replace `--device cuda:0`
with `--device cpu --plan-only` and use separate output directories.
Resume an interrupted run with the original command plus `--resume`, keeping
the code, data, paths and environment unchanged.

On an NVIDIA GeForce RTX 4070 the main study used 25.3389 GPU-hours and
adversarial training used 2.62138 GPU-hours, approximately **27.96 GPU-hours**
combined. Forward MACs estimate convolution and linear work. Measured wall
time also includes backward passes, caching and other overhead.

## Rebuild reports from saved results

The following commands use the **submission ZIP** without training or downloading
data. For a completed fresh run, substitute `reproductions/` for `saved_results/`.
In the ZIP copies of both run configurations, `data_dir` is shown as `data/`
to omit the local username. Recorded source hashes and measurements are unchanged.

| Study | Summary table in the ZIP |
| --- | --- |
| Main | `saved_results/main_study/experiment/results/main/main_aggregate.csv` |
| Adversarial training | `saved_results/adversarial_training/reports/aggregate.csv` |

Redraw the main comparison and sensitivity figures from saved tables. Choose a
new output path if `reproductions/redrawn` already exists.

```bash
.venv/bin/python scripts/full_reproduction_report.py figures \
    --input saved_results/main_study/experiment/results \
    --output reproductions/redrawn
```

The training reporter writes tables and figures into its input directory.
Run this Bash block to copy the configuration, job plan, raw records and state
files into a unique working directory each time. The reporter checks the raw
record hashes and uses the saved best and final epoch assignments.

```bash
mkdir -p reproductions &&
work=$(mktemp -d reproductions/training_report.XXXXXXXX) &&
cp -R saved_results/adversarial_training/{configuration.json,plan.json,raw,state} "$work/" &&
.venv/bin/python scripts/run_project.py training-report --output "$work"
```

**Historical commands.** `check` and `report` in `scripts/run_project.py` require
the [original snapshot](docs/reproducibility/baseline.tsv), including datasets,
checkpoints, results, figures, logs and the [recorded environment](docs/reproducibility/environment.tsv).
Running without arguments defaults to `report`. Neither distribution includes
that full archive. Recorded hashes describe the source versions used at run time.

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

ChatGPT and OpenAI Codex assisted with understanding and adapting the upstream
implementation, generating code, developing and debugging experiments, processing
data, plotting and documentation. Codex also assisted with packaging and
validation. Source comments describe specific contributions where established.

See [CITATION.cff](CITATION.cff) and the original [MIT licence](LICENSE).
