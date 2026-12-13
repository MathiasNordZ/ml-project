"""Audit the attack path and run isolated five-epoch learning-rate pilots."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import torch
from torch.nn import functional as F

from portfolio.attacks import pgd
from portfolio.common import SMALLCNN_ARCH, make_dataset, make_model, set_seed
from portfolio.advanced.common import configure, hardware, save_csv, save_json, validate_device
from portfolio.advanced.train import split_indices
from portfolio.evaluate_attacks import seed_attack


def audit_attack(model, x, y, epsilon=8/255, step_size=2/255):
    """Check actual PGD initialization, update, projection, modes, and gradients."""
    model.eval()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    starts = []
    modes = []

    def capture(module, inputs):
        if len(starts) < 2:
            starts.append(inputs[0].detach().clone())
        modes.append(all(not layer.training for layer in model.modules()))

    seed_attack(4100, 0)
    expected_start = (x + torch.empty_like(x).uniform_(-epsilon, epsilon)).clamp(0, 1)
    seed_attack(4100, 0)
    hook = model.register_forward_pre_hook(capture)
    adversarial = pgd(model, x, y, epsilon, step_size, 10)
    hook.remove()
    assert torch.equal(starts[0], expected_start)
    initial = starts[0].clone().requires_grad_()
    loss = F.cross_entropy(model(initial), y)
    gradient = torch.autograd.grad(loss, initial)[0]
    expected_next = initial.detach() + step_size * gradient.sign()
    expected_next = torch.maximum(torch.minimum(expected_next, x + epsilon), x - epsilon).clamp(0, 1)
    torch.testing.assert_close(starts[1], expected_next, atol=1e-6, rtol=0)
    assert adversarial.ge(0).all() and adversarial.le(1).all()
    assert (adversarial - x).abs().max() <= epsilon + 1e-7
    assert len(modes) == 10 and all(modes)
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not adversarial.requires_grad
    assert gradient.isfinite().all() and gradient.abs().sum() > 0

    optimizer = torch.optim.SGD(model.parameters(), lr=.003, momentum=.9, weight_decay=5e-4)
    batch_norms = [layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
    tracked = [layer.num_batches_tracked.clone() for layer in batch_norms]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    training_loss = F.cross_entropy(model(adversarial), y)
    training_loss.backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all()
               for parameter in model.parameters())
    parameter_gradient = float(torch.stack([p.grad.detach().norm() for p in model.parameters()]).norm())
    weights = [p.detach().clone() for p in model.parameters()]
    optimizer.step()
    delta = float(torch.stack([(p.detach() - old).norm()
                              for p, old in zip(model.parameters(), weights)]).norm())
    assert delta > 0 and parameter_gradient > 0
    assert all(int(layer.num_batches_tracked) == int(count) + 1
               for layer, count in zip(batch_norms, tracked))
    optimizer.zero_grad(set_to_none=True)
    assert all(parameter.grad is None for parameter in model.parameters())
    return {
        "input_min": float(x.min()), "input_max": float(x.max()),
        "epsilon": epsilon, "step_size": step_size, "attack_steps": len(modes),
        "max_perturbation": float((adversarial - x).abs().max()),
        "random_start_matches": True, "first_step_matches": True,
        "attack_batchnorm_and_parameters_unchanged": True,
        "all_attack_forwards_eval_mode": True, "parameter_gradients_not_accumulated_by_attack": True,
        "attack_output_detached": True, "training_loss": float(training_loss.detach()),
        "parameter_gradient_norm": parameter_gradient, "parameter_update_norm": delta,
        "optimization_batchnorm_updates_once": True,
        "input_gradient_norm": float(gradient.norm()),
    }


def run(args):
    device = validate_device(args.device)
    configure(args.output, {
        "dataset": args.dataset, "seed": 0, "learning_rates": [.1, .03, .01, .003],
        "pilot_epochs": 5, "schedule_epochs": 20, "batch_size": 128,
        "attack_steps": 10, "epsilon": 8/255, "step_size": 2/255,
        "validation_fraction": .1, "split_seed": 2026, "validation_steps": 20,
        **hardware(device),
    })
    if (args.output / "summary.csv").is_file():
        print(f"Reusing completed diagnosis in {args.output}", flush=True)
        print(pd.read_csv(args.output / "summary.csv").to_string(index=False), flush=True)
        return
    if not (args.output / "attack_audit.json").exists():
        data = make_dataset(args.dataset, args.data_dir, train=True)
        labels = data.labels if args.dataset == "svhn" else data.targets
        training, validation = split_indices(labels, .1, 2026)
        images, targets = zip(*(data[index] for index in training[:128]))
        x, y = torch.stack(images).to(device), torch.tensor(targets, device=device)
        raw = torch.as_tensor(data.data[training[0]].copy())
        if raw.shape[-1] == 3:
            raw = raw.permute(2, 0, 1)
        error = float((x[0].cpu() - raw.float()/255).abs().max())
        assert error == 0
        set_seed(0)
        model = make_model(SMALLCNN_ARCH, 10).to(device)
        audit = audit_attack(model, x, y)
        audit.update(
            dataset=args.dataset, training_examples=len(training), validation_examples=len(validation),
            training_validation_overlap=len(set(training) & set(validation)),
            to_tensor_scaling_max_error=error, transform=str(data.transform),
        )
        save_json(args.output / "attack_audit.json", audit)
        del model, data, x, y
        print("Attack, BatchNorm, gradient, and parameter-update audit passed.", flush=True)
    for lr in (.1, .03, .01, .003):
        output = args.output / f"lr_{str(lr).replace('.', 'p')}"
        command = [
            sys.executable, "-u", "-m", "portfolio.advanced.train", "--dataset", args.dataset,
            "--arch", SMALLCNN_ARCH, "--method", "pgd", "--seeds", "0",
            "--epochs", "20", "--stop-after-epochs", "5", "--record-diagnostics",
            "--attack-steps", "10", "--epsilon", str(8/255), "--step-size", str(2/255),
            "--batch-size", "128", "--workers", "2", "--lr", str(lr),
            "--validation-steps", "20", "--validation-restarts", "1", "--split-seed", "2026",
            "--data-dir", args.data_dir, "--device", args.device, "--output", str(output),
        ]
        print("Running pilot at learning rate", lr, flush=True)
        subprocess.run(command, check=True)
    summarize(args.output, args.dataset)


def summarize(output, dataset):
    per_epoch = []
    results = []
    splits = set()
    initializations = set()
    for lr in (.1, .03, .01, .003):
        folder = output / f"lr_{str(lr).replace('.', 'p')}" / f"{dataset}_smallcnn_flat_pgd_constant_seed0"
        state = torch.load(folder / "epoch0005.pt", map_location="cpu")
        splits.add(state["split_sha256"])
        initializations.add(state["initial_parameter_sha256"])
        history = pd.DataFrame(state["history"])
        history["lr_initial"] = lr
        per_epoch.extend(history.to_dict("records"))
        best = history.sort_values(["robust_accuracy", "epoch"], ascending=[False, True]).iloc[0]
        last = history.iloc[-1]
        counts = json.loads(last["clean_prediction_counts"])
        results.append({
            "lr": lr, "best_epoch": int(best["epoch"]),
            "best_robust_accuracy": best["robust_accuracy"],
            "best_epoch_clean_accuracy": best["clean_accuracy"],
            "final_clean_accuracy": last["clean_accuracy"],
            "final_robust_accuracy": last["robust_accuracy"], "final_train_loss": last["train_loss"],
            "final_gradient_norm": last["gradient_norm_mean"],
            "final_feature_gradient_norm": last["feature_gradient_norm_mean"],
            "final_parameter_update_norm": last["parameter_update_norm_mean"],
            "final_feature_zero_fraction": last["final_feature_zero_fraction"],
            "final_prediction_classes": sum(count > 0 for count in counts),
            "final_max_class_fraction": max(counts)/sum(counts),
            "train_seconds": history["train_seconds"].sum(),
            "validation_seconds": history["validation_seconds"].sum(),
            "projected_20_epoch_seconds": (
                history["train_seconds"].sum() + history["validation_seconds"].sum()) * 4,
            "batchnorm_audit_passed": bool(history["batchnorm_modes_correct"].all()),
            "attack_gradient_audit_passed": bool(history["attack_parameter_gradients_unchanged"].all()),
        })
    if len(splits) != 1 or len(initializations) != 1:
        raise ValueError("Pilot validation splits or parameter initializations differ")
    save_csv(output / "epochs.csv", per_epoch)
    save_csv(output / "summary.csv", results)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("svhn", "cifar10"), default="svhn")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
