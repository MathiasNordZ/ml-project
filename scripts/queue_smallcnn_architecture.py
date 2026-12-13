"""Wait for the restart experiment to finish successfully, then run SmallCNN."""

import argparse
import csv
from itertools import product
from pathlib import Path
import subprocess
import time


def process_start_ticks(pid):
    try:
        # The process name in parentheses can contain spaces.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19])
    except FileNotFoundError:
        return None


def verify_summary(directory):
    with (directory / "per_seed.csv").open(newline="") as handle:
        seeds = list(csv.DictReader(handle))
    with (directory / "aggregate.csv").open(newline="") as handle:
        aggregates = list(csv.DictReader(handle))
    expected = set(product(
        ("cifar10", "svhn"), ("clean", "pgd"),
        ("full_pgd", "early_stopped_pgd", "spiking_pgd"), (1, 3, 5), range(5),
    ))
    actual = set()
    for row in seeds:
        key = (row["dataset"], row["method"], row["attack"], int(row["restarts"]), int(row["seed"]))
        examples = 10000 if row["dataset"] == "cifar10" else 26032
        if (row["experiment"] != "restarts" or row["arch"] != "resnet18"
            or int(row["epsilon_255"]) != 8 or int(row["step_size_255"]) != 2
            or int(row["examples"]) != examples):
            raise ValueError("The restart summary does not contain the expected full-test protocol")
        actual.add(key)
    if actual != expected or len(seeds) != len(expected):
        raise ValueError("The restart summary is incomplete or contains duplicate seeds")
    expected_groups = {key[:-1] for key in expected}
    actual_groups = {
        (row["dataset"], row["method"], row["attack"], int(row["restarts"]))
        for row in aggregates if int(row["seed_count"]) == 5
    }
    if actual_groups != expected_groups or len(aggregates) != len(expected_groups):
        raise ValueError("The aggregate restart summary is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--start-ticks", type=int, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    print(f"Waiting for restart experiment PID {args.wait_pid}", flush=True)
    while process_start_ticks(args.wait_pid) == args.start_ticks:
        time.sleep(30)
    verify_summary(args.summary)
    print("Restart experiment finished and its full five-seed summary is complete.", flush=True)
    print("Starting SmallCNN training, evaluation, and reporting.", flush=True)
    subprocess.run(["bash", "scripts/run_smallcnn_architecture.sh", "all"],
                   cwd=project, check=True)
    print("SmallCNN training, evaluation, and reporting completed successfully.", flush=True)


if __name__ == "__main__":
    main()
