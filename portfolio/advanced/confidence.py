"""Save reusable attack logits and analyse confidence and softmax detection."""
# OpenAI Codex checked how this analysis pairs saved logits by image to
# measure confidence on successful attacks without rerunning the attack.

import argparse
import copy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import load_checkpoint_model, make_dataset
from portfolio.evaluate_attacks import (
    DEFAULT_RHO_CANDIDATES, matched_pgd_steps, measure_rho_candidates, seed_attack, timed_attack,
)
from portfolio.advanced.common import (
    checkpoint_identity, configure, hardware, save_csv, save_tensor, validate_device,
)
from portfolio.report_data import TEST_EXAMPLES
from spiking import SpikingModel


def auroc(negative_scores, positive_scores):
    """P(positive > negative), with half credit for ties and NaN for empty groups."""
    negative = np.asarray(negative_scores, dtype=float)
    positive = np.asarray(positive_scores, dtype=float)
    if not np.isfinite(np.concatenate([negative, positive])).all():
        raise ValueError("AUROC scores must be finite")
    if not len(negative) or not len(positive):
        return float("nan")
    ranks = pd.Series(np.concatenate([negative, positive])).rank(method="average")
    n = len(positive)
    return float((ranks.iloc[len(negative):].sum() - n * (n + 1) / 2)
                 / (n * len(negative)))


def analyse_archive(archive):
    labels = archive["labels"].long()
    clean = archive["clean_logits"]
    if clean.shape != (len(labels), 10) or not clean.isfinite().all():
        raise ValueError("Expected finite clean logits with shape N by 10")
    if labels.ndim != 1 or not ((labels >= 0) & (labels < 10)).all():
        raise ValueError("Invalid class labels")
    clean_prob = clean.softmax(1)
    clean_correct = clean.argmax(1).eq(labels)
    ids = archive["sample_indices"]
    if len(ids) != len(labels) or len(torch.unique(ids)) != len(ids):
        raise ValueError("Archive requires unique sample indices")
    records = []
    for attack in archive["attacks"]:
        logits = attack["logits"]
        if logits.shape != clean.shape or not logits.isfinite().all():
            raise ValueError("Invalid adversarial logits")
        probability = logits.softmax(1)
        adv_correct = logits.argmax(1).eq(labels)
        for i in range(len(labels)):
            records.append({
                **archive["cohort"], "sample_index": int(ids[i]), "label": int(labels[i]),
                "attack": attack["attack"], "target_budget": attack["target_budget"],
                "rho": attack["rho"], "steps": attack["steps"],
                "compute_fraction": attack["compute_fraction"],
                "clean_correct": bool(clean_correct[i]), "adv_correct": bool(adv_correct[i]),
                "successful": bool(clean_correct[i] and not adv_correct[i]),
                "clean_msp": float(clean_prob[i].max()),
                "adv_msp": float(probability[i].max()),
                "adv_true_class_probability": float(probability[i, labels[i]]),
                "adv_entropy": float(-(probability[i] * probability[i].clamp_min(1e-30).log()).sum()),
            })
    return records


def collect(args):
    device = validate_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    if isinstance(model, SpikingModel):
        raise ValueError("Use a plain clean/PGD checkpoint for this comparison")
    cohort = {key: checkpoint[key] for key in ("dataset", "arch", "method", "seed")}
    spec = {
        **checkpoint_identity(args.checkpoint), **cohort, **hardware(device),
        "attack_seed": args.seed, "epsilon": args.epsilon, "step_size": args.step_size,
        "steps": args.steps, "budgets": args.budgets, "rho_candidates": args.rho_candidates,
        "calibration_batches": args.calibration_batches, "batch_size": args.batch_size,
        "max_batches": args.max_batches, "workers": args.workers,
        "data_dir": str(Path(args.data_dir).resolve()), "format_version": 1,
    }
    configure(args.output, spec)
    train = make_dataset(checkpoint["dataset"], args.data_dir, train=True)
    test = make_dataset(checkpoint["dataset"], args.data_dir, train=False)
    spike = SpikingModel(copy.deepcopy(model), fold_bn=False).to(device).eval()
    loader_args = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    params = SimpleNamespace(**vars(args))
    calibration = list(islice(DataLoader(train, **loader_args), args.calibration_batches))
    if len(calibration) != args.calibration_batches:
        raise ValueError("Insufficient calibration data")
    measurements = measure_rho_candidates(spike, calibration, params, device)
    choices = {budget: min(measurements, key=lambda rho: abs(measurements[rho] - budget))
               for budget in args.budgets}
    batches = DataLoader(test, **loader_args)
    for batch, (x, y) in enumerate(islice(batches, args.max_batches or None)):
        output = args.output / f"batch{batch:05d}.pt"
        if output.exists():
            print(f"Reusing {output}")
            continue
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            clean_logits = model(x).cpu()
        records = []

        def record(name, adv, steps, fraction, seconds, budget, rho):
            with torch.no_grad():
                logits = model(adv).cpu()
            records.append(dict(
                attack=name, logits=logits, steps=steps, compute_fraction=fraction,
                seconds=seconds, target_budget=budget, rho=rho,
            ))

        attack_seed = args.seed * 1_000_000
        seed_attack(attack_seed, batch)
        adv_full, seconds_full = timed_attack(
            lambda: pgd(model, x, y, args.epsilon, args.step_size, args.steps), device)
        record("full_pgd", adv_full, args.steps, 1., seconds_full, 1., None)
        for rho in sorted(set(choices.values())):
            seed_attack(attack_seed, batch)
            (adv, fraction), seconds = timed_attack(
                lambda: spiking_pgd(spike, x, y, args.epsilon, args.step_size, args.steps, rho),
                device)
            early_steps = matched_pgd_steps(args.steps, fraction)
            if early_steps == args.steps:
                adv_early, early_seconds = adv_full, seconds_full
            else:
                seed_attack(attack_seed, batch)
                adv_early, early_seconds = timed_attack(
                    lambda: pgd(model, x, y, args.epsilon, args.step_size, early_steps), device)
            for budget, selected in choices.items():
                if selected == rho:
                    record("spiking_pgd", adv, args.steps, fraction, seconds, budget, rho)
                    record("early_stopped_pgd", adv_early, early_steps, early_steps / args.steps,
                           early_seconds, budget, rho)
        archive = {
            "cohort": {**cohort, "attack_seed": args.seed}, "spec": spec,
            "sample_indices": torch.arange(batch * args.batch_size, batch * args.batch_size + len(y)),
            "labels": y.cpu(), "clean_logits": clean_logits, "attacks": records,
        }
        save_tensor(output, archive)
        print(f"Saved {output}", flush=True)


def report(args):
    records = []
    specs = []
    for path in args.archives:
        archive = torch.load(path, map_location="cpu")
        records.extend(analyse_archive(archive))
        specs.append(archive["spec"])
    # Exclude checkpoint identity and cohort while checking the evaluation protocol.
    protocol_keys = ["attack_seed", "epsilon", "step_size", "steps", "budgets",
                     "rho_candidates", "calibration_batches", "batch_size", "max_batches", "data_dir"]
    protocols = [{key: spec[key] for key in protocol_keys if key != "attack_seed"} for spec in specs]
    if any(protocol != protocols[0] for protocol in protocols):
        raise ValueError("Archives have different evaluation protocols")
    configure(args.output, {"sources": [str(p.resolve()) for p in args.archives], "specs": specs})
    data = pd.DataFrame(records)
    cohort = ["dataset", "arch", "method", "seed", "attack_seed"]
    keys = [*cohort, "attack", "target_budget"]
    if data.duplicated([*keys, "sample_index"]).any():
        raise ValueError("Duplicate sample in the same attack cohort")
    for _, rows in data.groupby(cohort):
        group = rows.iloc[0]
        matches = [spec for spec in specs if all(
            spec[key] == group[key] for key in ("dataset", "arch", "method", "seed")
        )]
        if len({spec["checkpoint_sha256"] for spec in matches}) != 1:
            raise ValueError("One cohort refers to multiple model checkpoints")
        spec = matches[0]
        expected = TEST_EXAMPLES[group["dataset"]]
        if spec["max_batches"]:
            expected = min(expected, spec["max_batches"] * spec["batch_size"])
        for _, point in rows.groupby(["attack", "target_budget"]):
            if sorted(point["sample_index"].tolist()) != list(range(expected)):
                raise ValueError("Incomplete evaluation archive. Finish collection before reporting.")
    summaries = []
    for key, rows in data.groupby(keys):
        success = rows.loc[rows["successful"]]
        clean_correct = rows.loc[rows["clean_correct"]]
        summaries.append({
            **dict(zip(keys, key)), "examples": len(rows), "successful_examples": len(success),
            "robust_accuracy": rows["adv_correct"].mean(),
            "conditional_success_rate": len(success) / len(clean_correct) if len(clean_correct) else np.nan,
            "successful_msp_mean": success["adv_msp"].mean(),
            "successful_msp_median": success["adv_msp"].median(),
            "successful_msp_q25": success["adv_msp"].quantile(.25),
            "successful_msp_q75": success["adv_msp"].quantile(.75),
            "successful_true_probability": success["adv_true_class_probability"].mean(),
            "successful_entropy": success["adv_entropy"].mean(),
            # Adversarial is the positive class. Lower MSP produces a higher detector score.
            "detection_auroc_all": auroc(1 - rows["clean_msp"], 1 - rows["adv_msp"]),
            "detection_auroc_successful_paired": auroc(
                1 - success["clean_msp"], 1 - success["adv_msp"]),
            "compute_fraction": rows["compute_fraction"].mean(),
        })
    per_seed = pd.DataFrame(summaries)
    group = ["dataset", "arch", "method", "attack", "target_budget"]
    if per_seed.duplicated([*group, "seed"]).any():
        raise ValueError("Use one attack initialization seed per training seed for aggregation")
    metrics = ["robust_accuracy", "conditional_success_rate", "successful_msp_mean",
               "detection_auroc_all", "detection_auroc_successful_paired", "compute_fraction"]
    aggregate = per_seed.groupby(group)[metrics].agg(["mean", "std", "count"])
    aggregate.columns = ["_".join(col) for col in aggregate.columns]
    save_csv(args.output / "examples.csv", records)
    save_csv(args.output / "per_seed.csv", summaries)
    save_csv(args.output / "aggregate.csv", aggregate.reset_index())
    print(f"Confidence report saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("collect")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--data-dir", default="data")
    generate.add_argument("--device", default="cuda:0")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--batch-size", type=int, default=64)
    generate.add_argument("--workers", type=int, default=2)
    generate.add_argument("--max-batches", type=int, default=0)
    generate.add_argument("--calibration-batches", type=int, default=4)
    generate.add_argument("--steps", type=int, default=20)
    generate.add_argument("--epsilon", type=float, default=8/255)
    generate.add_argument("--step-size", type=float, default=2/255)
    generate.add_argument("--budgets", nargs="+", type=float, default=[.25,.5,.75])
    generate.add_argument("--rho-candidates", default=DEFAULT_RHO_CANDIDATES)
    analysis = sub.add_parser("report")
    analysis.add_argument("--archives", type=Path, nargs="+", required=True)
    analysis.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        candidates = [float(rho) for rho in args.rho_candidates.split(",")]
        if (min(args.steps, args.batch_size, args.calibration_batches) < 1
            or min(args.workers, args.max_batches, args.epsilon, args.step_size) < 0
            or not all(np.isfinite(candidates)) or min(candidates) < 0
            or any(not 0 < b <= 1 for b in args.budgets)):
            parser.error("Invalid attack or data configuration")
        collect(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
