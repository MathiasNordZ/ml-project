"""Compare full PGD with compute-matched early-stop PGD and Spiking-PGD."""
# OpenAI Codex documented how the portfolio matches dense iterations to the
# measured forward cost of Spiking-PGD for a comparable baseline.

import argparse
import copy
import csv
import time

import torch
from torch.utils.data import DataLoader

from spiking import SpikingModel
from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import ensure_parent, get_device, load_checkpoint_model, make_dataset


DEFAULT_RHO_CANDIDATES = (
    "0,0.0001,0.00025,0.0005,0.001,0.0015,0.002,0.003,0.004,"
    "0.005,0.006,0.007,0.008,0.009,0.01,0.012,0.014,0.016,"
    "0.018,0.02,0.025,0.03"
)


def parse_csv_floats(value):
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values or any(value <= 0 or value > 1 for value in values):
        raise argparse.ArgumentTypeError("budgets must be in (0, 1]")
    return sorted(set(values))


def seed_attack(seed, batch_index):
    """Give every attack on a batch the same random-start stream."""
    value = seed + batch_index
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_attack(fn, device):
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, time.perf_counter() - start


def measure_rho_candidates(spike_model, batches, args, device):
    """Measure candidate compute fractions on training batches, not test data."""
    candidates = [float(item) for item in args.rho_candidates.split(",")]
    if not candidates or any(rho < 0 for rho in candidates):
        raise ValueError("rho candidates must be comma-separated non-negative values")

    measurements = {}
    for rho in candidates:
        fractions = []
        for batch_index, (x, y) in enumerate(batches):
            x, y = x.to(device), y.to(device)
            seed_attack(args.seed, batch_index)
            _, fraction = spiking_pgd(
                spike_model, x, y, args.epsilon, args.step_size, args.steps, rho
            )
            fractions.append(fraction)
        mean_fraction = sum(fractions) / max(len(fractions), 1)
        measurements[rho] = mean_fraction
    return measurements


def matched_pgd_steps(steps, spike_fraction):
    """Round achieved Spiking-PGD work to dense iterations, bounded by 1 and steps.

    spike_fraction is the MAC-weighted fraction for this run. Integer steps
    can leave a residual cost difference even after matching.
    """
    # For example, 34% of PGD-20 gives 6.8 steps, so the baseline uses 7 (35%).
    return max(1, min(steps, round(steps * spike_fraction)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output", default="./results/attack_comparison.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="maximum scored batches; 0 scores the remaining test split")
    parser.add_argument("--calibration-batches", type=int, default=4,
                        help="training batches reserved only for rho calibration")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--step-size", type=float, default=2 / 255)
    parser.add_argument("--steps", type=int, default=20,
                        help="full-PGD reference iterations and Spiking-PGD iterations")
    parser.add_argument("--budgets", type=parse_csv_floats,
                        default=parse_csv_floats("0.25,0.5,0.75,1.0"),
                        help="target fractions of full-PGD forward MACs")
    parser.add_argument("--rho", type=float, default=0.02,
                        help="fallback rho if --calibration-batches is 0")
    parser.add_argument(
        "--rho-candidates",
        default=DEFAULT_RHO_CANDIDATES,
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.calibration_batches < 0:
        parser.error("--calibration-batches cannot be negative")

    device = get_device(args.device)
    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    dataset = make_dataset(checkpoint["dataset"], args.data_dir, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    calibration_dataset = make_dataset(checkpoint["dataset"], args.data_dir, train=True)
    calibration_loader = DataLoader(calibration_dataset, batch_size=args.batch_size,
                                    shuffle=False, num_workers=args.workers,
                                    pin_memory=device.type == "cuda")

    base = copy.deepcopy(model.model if isinstance(model, SpikingModel) else model).eval()
    spike_model = SpikingModel(copy.deepcopy(base), rho=args.rho, fold_bn=False)
    spike_model.to(device).eval()

    calibration = []
    calibration_iterator = iter(calibration_loader)
    for _ in range(args.calibration_batches):
        try:
            calibration.append(next(calibration_iterator))
        except StopIteration:
            break
    if args.calibration_batches and not calibration:
        parser.error("no calibration batches available; set --calibration-batches 0 to use --rho")

    if args.calibration_batches:
        candidate_measurements = measure_rho_candidates(
            spike_model, calibration, args, device
        )
    else:
        candidate_measurements = {}

    calibration_choices = {}
    for budget in args.budgets:
        if args.calibration_batches:
            rho = min(candidate_measurements,
                      key=lambda candidate: abs(candidate_measurements[candidate] - budget))
            measured = candidate_measurements[rho]
        else:
            rho, measured = args.rho, float("nan")
        calibration_choices[budget] = (rho, measured)
        print(f"budget={budget:.0%}: rho={rho:g}, calibration compute={measured:.3f}")

    # Several requested budgets can map to the same threshold. Evaluate that
    # threshold once and report its measured test-set cost as the operating point.
    operating_points = {}
    for budget, (rho, measured) in calibration_choices.items():
        if rho not in operating_points:
            operating_points[rho] = {"budgets": [], "calibration_fraction": measured}
        operating_points[rho]["budgets"].append(budget)

    rows = []
    clean_correct = total = scored_batches = 0
    for batch_index, (x, y) in enumerate(loader):
        if args.max_batches and scored_batches >= args.max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            clean_correct += base(x).argmax(1).eq(y).sum().item()
        total += y.numel()

        seed_attack(args.seed, batch_index + args.calibration_batches)
        adv_full, elapsed = timed_attack(
            lambda: pgd(base, x, y, args.epsilon, args.step_size, args.steps), device
        )
        # All three main-study scores count post-attack predictions. A clean
        # mistake does not exclude an image from the numerator or denominator.
        full_correct = base(adv_full).argmax(1).eq(y).sum().item()
        rows.append({"attack": "full_pgd", "target_budget": 1.0,
                     "compute_fraction": 1.0, "steps": args.steps,
                     "rho": "", "batch": scored_batches,
                     "robust_correct": full_correct, "examples": y.numel(),
                     "seconds": elapsed})

        for rho, point in operating_points.items():
            # rho=0 recomputes every layer, so this is the already-recorded full
            # PGD reference. Avoid running the identical attack a second time.
            if rho == 0:
                continue
            target_label = ",".join(f"{budget:.2f}" for budget in point["budgets"])
            calibration_fraction = point["calibration_fraction"]
            seed_attack(args.seed, batch_index + args.calibration_batches)
            (adv_spike, spike_fraction), spike_elapsed = timed_attack(
                lambda: spiking_pgd(spike_model, x, y, args.epsilon,
                                    args.step_size, args.steps, rho), device
            )
            spike_correct = base(adv_spike).argmax(1).eq(y).sum().item()
            # Match the early-stop baseline to this batch's observed Spiking-PGD
            # forward MAC fraction, not the requested/calibration budget.
            early_steps = matched_pgd_steps(args.steps, spike_fraction)
            early_fraction = early_steps / args.steps
            compute_gap = abs(early_fraction - spike_fraction)
            if early_steps < args.steps:
                seed_attack(args.seed, batch_index + args.calibration_batches)
                adv_early, early_elapsed = timed_attack(
                    lambda: pgd(base, x, y, args.epsilon, args.step_size, early_steps), device
                )
                early_correct = base(adv_early).argmax(1).eq(y).sum().item()
                rows.append({"attack": "early_stopped_pgd", "target_budget": target_label,
                             "compute_fraction": early_fraction, "steps": early_steps,
                             "rho": "", "calibration_fraction": calibration_fraction,
                             "compute_gap": compute_gap, "batch": scored_batches,
                             "robust_correct": early_correct, "examples": y.numel(),
                             "seconds": early_elapsed})
            rows.append({"attack": "spiking_pgd", "target_budget": target_label,
                         "compute_fraction": spike_fraction, "steps": args.steps,
                         "rho": rho, "calibration_fraction": calibration_fraction,
                         "compute_gap": compute_gap, "batch": scored_batches,
                         "robust_correct": spike_correct, "examples": y.numel(),
                         "seconds": spike_elapsed})

        scored_batches += 1

    ensure_parent(args.output)
    fields = ["attack", "target_budget", "compute_fraction", "steps", "rho",
              "calibration_fraction", "compute_gap", "batch", "robust_correct",
              "examples", "seconds"]
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Clean accuracy on scored data: {clean_correct / max(total, 1):.4f} ({total} examples)")
    print(f"Scored batches: {scored_batches}; calibration batches from training split: {len(calibration)}")
    print(f"Wrote per-batch results to {args.output}")


if __name__ == "__main__":
    main()
