"""Summarize recorded training time for the 40 models used in the report.

Only checkpoint metadata is read on CPU. No model is built or evaluated.
"""

from itertools import product
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)


def recorded_times():
    rows = []
    for dataset, arch, method, seed in product(
        ("cifar10", "svhn"), ("resnet18", "smallcnn_flat"), ("clean", "pgd"), SEEDS,
    ):
        directory = ROOT / "checkpoints"
        if arch == "smallcnn_flat":
            directory /= "smallcnn_flat_corrected_v2"
        suffix = "_lr003" if (dataset, arch, method) == ("svhn", "resnet18", "pgd") else ""
        path = directory / f"{dataset}_{arch}_{method}_seed{seed}{suffix}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(dataset=dataset, arch=arch, method=method, seed=seed)
        if any(checkpoint.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected checkpoint metadata: {path}")
        config = checkpoint.get("training_config", {})
        device = config.get("device", "unrecorded")
        gpu = str(device).startswith("cuda")
        seconds = checkpoint.get("train_seconds")
        hours = checkpoint.get("train_gpu_hours") if gpu else None
        rows.append({
            **expected,
            "checkpoint": str(path.relative_to(ROOT)),
            "training_device": device,
            "training_gpu": config.get("hardware", "unrecorded") if gpu else "unrecorded",
            "training_hours": seconds / 3600 if seconds is not None else None,
            "recorded_gpu_hours": hours,
            "reused_from": checkpoint.get("reused_from", ""),
        })
    return pd.DataFrame(rows)


def write_report(output):
    output.mkdir(parents=True, exist_ok=False)
    per_seed = recorded_times()
    groups = per_seed.groupby(["dataset", "arch", "method", "training_gpu"])
    summary = groups[["training_hours", "recorded_gpu_hours"]].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.join(groups.seed.nunique().rename("seeds")).reset_index()
    per_seed.to_csv(output / "per_seed.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)

    known = per_seed.recorded_gpu_hours.notna()
    lines = [
        "# Recorded compute for the reported models", "",
        "Training seeds: **0, 1, 2, 3, 4** for each dataset/architecture/training method.", "",
        "| Dataset | Model | Training | Training GPU | Seeds with GPU hours | GPU hours per seed (mean ± sample SD) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.itertuples():
        value = (f"{row.recorded_gpu_hours_mean:.6f} ± {row.recorded_gpu_hours_std:.6f}"
                 if row.recorded_gpu_hours_count == 5 else "unrecorded")
        lines.append(f"| {row.dataset} | {row.arch} | {row.method} | {row.training_gpu} | "
                     f"{row.recorded_gpu_hours_count}/5 | {value} |")
    lines.extend([
        "",
        f"Known recorded training GPU time: **{per_seed.recorded_gpu_hours.sum(min_count=1):.6f} GPU-hours** "
        f"across {int(known.sum())}/40 models. GPU hours are unrecorded for {int((~known).sum())}/40 models.",
        "",
        "The selected checkpoints are counted once each. Older duplicate/reused files are not added again.",
        "Saved evaluation configurations identify an NVIDIA GeForce RTX 4070 with PyTorch 2.15.0+cu132.",
        "This does not establish the training device of historical ResNet-18 checkpoints.",
        "",
        "`per_seed.csv` also retains recorded training elapsed hours when the device is unknown. "
        "These values are not relabeled GPU hours. Undefined across-seed statistics remain blank.",
        "",
        "This is a partial training compute account, not total project GPU allocation. "
        "Evaluation/calibration, validation overhead, diagnostic pilots, failed runs and other work "
        "are not fully timed here. Summing attack rows would count some shared executions repeatedly. "
        "The total historical project GPU-hours cannot be verified from the saved evidence.",
        "",
        "Attack cost comparisons use measured executed Conv2d/Linear forward MACs and seed mean/SD "
        "in the saved result tables; MAC fractions are separate from runtime and GPU-hours.",
        "",
    ])
    (output / "compute_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    write_report(parser.parse_args().output)
