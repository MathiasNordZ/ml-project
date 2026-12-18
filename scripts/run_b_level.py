"""Isolated Task 5 command and optional sequential reproduction."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def combined(argv):
    from full_reproduction import main as full

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--include-b", action="store_true")
    parser.add_argument("--b-output", type=Path)
    parser.add_argument("--b-rho", type=float)
    parser.add_argument("--b-eval-rho", type=float)
    options, legacy = parser.parse_known_args(argv)
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("device", "workers", "data-dir"):
        shared.add_argument("--" + name)
    shared.add_argument("--output", type=Path)
    shared.add_argument("--plan-only", action="store_true")
    shared.add_argument("--smoke-only", action="store_true")
    args, _ = shared.parse_known_args(legacy)
    dest = options.b_output
    if args.output:
        dest = dest or args.output.with_name(args.output.name + "_b")
        a, b = args.output.resolve(), dest.resolve()
        if a.is_relative_to(b) or b.is_relative_to(a):
            parser.error("Choose separate E-C and B directories")
    command = []
    for key, value in (
        ("device", args.device),
        ("workers", args.workers),
        ("data-dir", args.data_dir),
        ("output", dest),
        ("rho", options.b_rho),
        ("eval-rho", options.b_eval_rho),
    ):
        if value is not None:
            command.extend(["--" + key, str(value)])
    if args.plan_only:
        command.append("--plan-only")
    if args.smoke_only:
        command.append("--smoke")
    full(legacy)
    main(command)


def main(argv=None, report=False):
    from portfolio.b_level.run import execute

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--rho", type=float, default=0.02)
    parser.add_argument("--eval-rho", type=float, default=0.02)
    parser.add_argument("--rho-schedule", choices=["constant", "exponential"], default="constant")
    parser.add_argument("--attack-steps", type=int, default=20, help="Spiking training only")
    parser.add_argument("--patience", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("smoke", "benchmark", "calibrate"):
        mode.add_argument("--" + flag, action="store_const", const=flag, dest="mode")
    parser.set_defaults(mode="full")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    args.seeds = sorted(
        args.seeds if args.seeds is not None else (range(5) if args.mode == "full" else [0])
    )
    if (
        len(set(args.seeds)) != len(args.seeds)
        or not set(args.seeds) <= set(range(5))
        or min(args.workers, args.patience) < 0
        or args.attack_steps < 1
        or not all(0 <= r < float("inf") for r in (args.rho, args.eval_rho))
    ):
        parser.error(
            "Use unique seeds 0–4, nonnegative workers, patience and thresholds, positive steps"
        )
    suffix = "" if args.mode == "full" else "_" + args.mode
    output = args.output or ROOT / "reproductions" / ("b_level_v1" + suffix)
    execute(output.resolve(), args, report)


if __name__ == "__main__":
    main()
