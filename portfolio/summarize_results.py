"""Aggregate per-batch attack CSVs into report-ready summary rows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(path, model_label):
    groups = defaultdict(lambda: {
        "correct": 0,
        "examples": 0,
        "compute_weighted": 0.0,
        "gap_weighted": 0.0,
        "steps_weighted": 0.0,
        "rhos": set(),
    })

    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["attack"], row["target_budget"])
            group = groups[key]
            examples = int(row["examples"])
            group["correct"] += int(row["robust_correct"])
            group["examples"] += examples
            group["compute_weighted"] += float(row["compute_fraction"]) * examples
            group["gap_weighted"] += float(row.get("compute_gap") or 0.0) * examples
            group["steps_weighted"] += int(row["steps"]) * examples
            if row.get("rho"):
                group["rhos"].add(row["rho"])

    rows = []
    for (attack, target_budget), group in sorted(
        groups.items(), key=lambda item: (float(item[0][1].split(",")[0]), item[0][0])
    ):
        n = group["examples"]
        rows.append({
            "model": model_label,
            "attack": attack,
            "requested_budget": target_budget,
            "examples": n,
            "robust_accuracy": group["correct"] / n,
            "measured_compute": group["compute_weighted"] / n,
            "compute_gap": group["gap_weighted"] / n,
            "mean_steps": group["steps_weighted"] / n,
            "rho": ";".join(sorted(group["rhos"])),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-file", required=True)
    parser.add_argument("--adv-file", required=True)
    parser.add_argument("--output", default="./results/attack_summary.csv")
    args = parser.parse_args()

    rows = summarize(args.clean_file, "standard") + summarize(args.adv_file, "adversarial")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "attack", "requested_budget", "examples", "robust_accuracy",
              "measured_compute", "compute_gap", "mean_steps", "rho"]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} summary rows to {output}")
    print("model,attack,requested_budget,robust_accuracy,measured_compute,compute_gap,mean_steps,rho")
    for row in rows:
        print(f"{row['model']},{row['attack']},{row['requested_budget']},"
              f"{row['robust_accuracy']:.4f},{row['measured_compute']:.4f},"
              f"{row['compute_gap']:.4f},{row['mean_steps']:.2f},{row['rho']}")


if __name__ == "__main__":
    main()
