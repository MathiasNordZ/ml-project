"""Run the adversarial training comparison on its own or after the main study."""
# OpenAI Codex added descriptive aliases for the training extension and
# checked that the combined command forwards both thresholds independently.

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def combined(argv):
    """Run the main protocol first, passing the extension its own output and thresholds.

    Parse extension flags separately so the original full parser still validates
    the remaining arguments. Both stages honour planning and smoke limits.
    """
    from full_reproduction import main as full

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--include-training", "--include-b", action="store_true")
    parser.add_argument("--training-output", "--b-output", type=Path)
    parser.add_argument("--training-rho", "--b-rho", type=float)
    parser.add_argument("--evaluation-rho", "--b-eval-rho", type=float)
    options, study_args = parser.parse_known_args(argv)
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("device", "workers", "data-dir"):
        shared.add_argument("--" + name)
    shared.add_argument("--output", type=Path)
    shared.add_argument("--plan-only", action="store_true")
    shared.add_argument("--smoke-only", action="store_true")
    args, _ = shared.parse_known_args(study_args)
    training_output = options.training_output
    if args.output:
        if training_output is None:
            legacy = args.output.with_name(args.output.name + "_b")
            training_output = args.output.with_name(args.output.name + "_adversarial_training")
            if "--include-b" in argv or (
                not training_output.exists() and (legacy / "configuration.json").is_file()
            ):
                training_output = legacy
        study_dir = args.output.resolve()
        training_dir = training_output.resolve()
        if study_dir.is_relative_to(training_dir) or training_dir.is_relative_to(study_dir):
            parser.error("Choose separate main study and adversarial training directories")
    training_args = []
    for key, value in (
        ("device", args.device),
        ("workers", args.workers),
        ("data-dir", args.data_dir),
        ("output", training_output),
        ("rho", options.training_rho),
        ("eval-rho", options.evaluation_rho),
    ):
        if value is not None:
            training_args.extend(["--" + key, str(value)])
    if args.plan_only:
        training_args.append("--plan-only")
    if args.smoke_only:
        training_args.append("--smoke")
    full(study_args)
    main(training_args)


def main(argv=None, report=False):
    from portfolio.adversarial_training.run import execute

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
    output = args.output or ROOT / "reproductions" / ("adversarial_training" + suffix)
    execute(output.resolve(), args, report)


if __name__ == "__main__":
    main()
