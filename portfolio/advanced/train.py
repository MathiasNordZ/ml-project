"""Adversarial training with held-out robust validation and immutable epoch checkpoints."""
# OpenAI Codex documented how this portfolio trainer generates adversarial
# inputs and uses held-out PGD accuracy to select an epoch without test scores.

import argparse
import hashlib
from itertools import islice
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import SMALLCNN_ARCH, make_dataset, make_model, set_seed
from portfolio.evaluate_attacks import seed_attack, synchronize
from portfolio.advanced.common import (
    configure, forward_counter, hardware, save_csv, save_json, save_tensor, validate_device,
)
from spiking import SpikingModel
from spiking.spiking_model import ThresholdScheduler


def split_indices(labels, fraction, seed):
    """Use a fixed stratified training/validation partition for every method and seed."""
    labels = torch.as_tensor(labels)
    generator = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for label in labels.unique(sorted=True):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        count = max(1, round(len(indices) * fraction))
        if count >= len(indices):
            raise ValueError("Each class needs at least one training and validation example")
        validation.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    return sorted(train), sorted(validation)


def epoch_rho(args, epoch):
    scheduler = ThresholdScheduler(args.rho_schedule, args.rho, max(args.epochs - 1, 1),
                                   args.rho_decay)
    return scheduler.get_threshold(epoch)


def training_attack(model, x, y, args, rho):
    """Return detached inputs for the parameter update, using the configured method.

    FGSM-RS uses one random-start PGD step with its own step size. Only the
    Spiking-PGD branch uses rho. Attack generation runs in evaluation mode
    so batch normalisation statistics change only during the training pass.
    """
    if args.method == "clean":
        model.eval()
        return x.detach()
    if args.method == "spiking":
        return spiking_pgd(model, x, y, args.epsilon, args.step_size, args.attack_steps, rho)[0]
    if args.method == "fgsm_rs":
        return pgd(model, x, y, args.epsilon, args.fgsm_step_size, 1)
    return pgd(model, x, y, args.epsilon, args.step_size, args.attack_steps)


def train_epoch(model, loader, optimizer, args, device, rho, diagnostics=False):
    start = time.perf_counter()
    seen = correct = 0
    loss_sum = 0.
    gradient_norms = []
    feature_gradient_norms = []
    update_norms = []
    prediction_counts = torch.zeros(10, dtype=torch.long, device=device)
    bn_checks = []
    attack_gradient_checks = []
    with forward_counter(model) as cost:
        for x, y in islice(loader, args.max_train_batches or None):
            x, y = x.to(device), y.to(device)
            audit_batch = diagnostics and seen == 0
            if audit_batch:
                batch_norms = [layer for layer in model.modules()
                               if isinstance(layer, torch.nn.BatchNorm2d)]
                tracked = [layer.num_batches_tracked.clone() for layer in batch_norms]
                buffers = [(layer.running_mean.clone(), layer.running_var.clone())
                           for layer in batch_norms]
                previous_gradients = [None if p.grad is None else p.grad.clone()
                                      for p in model.parameters()]
            # The attack raises loss by changing pixels with the weights fixed.
            # Keep BatchNorm statistics fixed during these repeated forwards.
            adv = training_attack(model, x, y, args, rho)
            if audit_batch:
                bn_checks.append(all(not layer.training
                    and torch.equal(layer.num_batches_tracked, count)
                    and torch.equal(layer.running_mean, mean)
                    and torch.equal(layer.running_var, variance)
                    for layer, count, (mean, variance) in zip(batch_norms, tracked, buffers)))
                attack_gradient_checks.append(all(
                    p.grad is None if previous is None else torch.equal(p.grad, previous)
                    for p, previous in zip(model.parameters(), previous_gradients)))
                if adv.requires_grad or any(not p.requires_grad for p in model.parameters()):
                    raise ValueError("Unexpected attack detachment or frozen model parameters")
            # Now minimise loss on the perturbed batch, updating the weights
            # and allowing BatchNorm to collect statistics again.
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(adv)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            if diagnostics:
                gradients = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
                feature_gradients = [p.grad.detach().norm() for name, p in model.named_parameters()
                                     if "classifier" not in name and p.grad is not None]
                gradient_norms.append(float(torch.stack(gradients).norm()))
                feature_gradient_norms.append(float(torch.stack(feature_gradients).norm()))
                before_update = [p.detach().clone() for p in model.parameters()]
                prediction_counts += torch.bincount(logits.detach().argmax(1), minlength=10)
            optimizer.step()
            if diagnostics:
                update_norms.append(float(torch.stack([
                    (p.detach() - before).norm()
                    for p, before in zip(model.parameters(), before_update)]).norm()))
            if audit_batch:
                bn_checks.append(all(layer.training
                    and int(layer.num_batches_tracked) == int(count) + 1
                    for layer, count in zip(batch_norms, tracked)))
            loss_sum += float(loss.detach()) * len(y)
            correct += int(logits.argmax(1).eq(y).sum())
            seen += len(y)
    synchronize(device)
    metrics = {
        "training_examples": seen, "train_loss": loss_sum / seen,
        "train_accuracy": correct / seen,
        "train_adversarial_accuracy": correct / seen if args.method != "clean" else float("nan"),
        "train_seconds": time.perf_counter() - start,
        "train_forward_macs": cost["forward_macs"],
    }
    if diagnostics:
        metrics.update(
            gradient_norm_mean=sum(gradient_norms) / len(gradient_norms),
            gradient_norm_max=max(gradient_norms),
            feature_gradient_norm_mean=sum(feature_gradient_norms) / len(feature_gradient_norms),
            parameter_update_norm_mean=sum(update_norms) / len(update_norms),
            zero_feature_gradient_batches=sum(value == 0 for value in feature_gradient_norms),
            finite_gradients=all(math.isfinite(value) for value in gradient_norms),
            batchnorm_modes_correct=all(bn_checks),
            attack_parameter_gradients_unchanged=all(attack_gradient_checks),
            train_prediction_counts=json.dumps(prediction_counts.tolist()),
        )
    return metrics


def validate(model, loader, args, device, diagnostics=False):
    """Validate with dense PGD, keeping the worst outcome across restarts.

    Robust validation accuracy requires a correct clean prediction and a
    correct prediction after every restart, divided by the full validation count.
    """
    start = time.perf_counter()
    clean = robust = seen = 0
    clean_counts = torch.zeros(10, dtype=torch.long, device=device)
    adversarial_counts = torch.zeros(10, dtype=torch.long, device=device)
    feature_zeros = feature_elements = 0
    model.eval()
    model.set_spiking_state(False)
    model.reset_state()
    with forward_counter(model) as cost:
        for batch, (x, y) in enumerate(islice(loader, args.max_val_batches or None)):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                feature_inputs = []
                if diagnostics:
                    head = getattr(model.model, "classifier", None)
                    if head is None:
                        head = model.model.fc
                    hook = head.register_forward_pre_hook(
                        lambda layer, inputs: feature_inputs.append(inputs[0]))
                clean_prediction = model(x).argmax(1)
                clean_correct = clean_prediction.eq(y)
                if diagnostics:
                    hook.remove()
                    clean_counts += torch.bincount(clean_prediction, minlength=10)
                    features = feature_inputs[0]
                    feature_zeros += int(features.eq(0).sum())
                    feature_elements += features.numel()
            survives = clean_correct.clone()
            for restart in range(args.validation_restarts):
                seed_attack(args.validation_seed + restart * 100_000, batch)
                adv = pgd(model, x, y, args.epsilon, args.step_size, args.validation_steps)
                with torch.no_grad():
                    prediction = model(adv).argmax(1)
                    survives &= prediction.eq(y)
                    if diagnostics and restart == 0:
                        adversarial_counts += torch.bincount(prediction, minlength=10)
            clean += int(clean_correct.sum())
            robust += int(survives.sum())
            seen += len(y)
    synchronize(device)
    metrics = {
        "validation_examples": seen, "clean_accuracy": clean / seen,
        "robust_accuracy": robust / seen, "validation_forward_macs": cost["forward_macs"],
        "validation_seconds": time.perf_counter() - start,
    }
    if diagnostics:
        metrics.update(
            clean_prediction_counts=json.dumps(clean_counts.tolist()),
            adversarial_prediction_counts=json.dumps(adversarial_counts.tolist()),
            final_feature_zero_fraction=feature_zeros / feature_elements,
        )
    return metrics


def rng_state(device):
    return {
        "torch": torch.get_rng_state(), "python": random.getstate(),
        "numpy": list(np.random.get_state()[:1]) + [
            np.random.get_state()[1].tolist(), *np.random.get_state()[2:]],
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def run(args, seed):
    """Train one seed or restore its last saved epoch, including random streams.

    Rank epochs by held-out robust accuracy. With zero minimum improvement,
    strict comparison retains the earliest maximum when scores tie.
    """
    device = validate_device(args.device)
    directory = args.output / (
        f"{args.dataset}_{args.arch}_{args.method}_{args.rho_schedule}_seed{seed}"
    )
    config = {key: value for key, value in vars(args).items() if key not in {"seeds", "output"}}
    config.update(data_dir=str(Path(args.data_dir).resolve()), seed=seed, **hardware(device))
    configure(directory, config)
    if (directory / "completed.json").exists():
        print(f"Reusing completed run {directory}")
        return
    existing = sorted(directory.glob("epoch*.pt"))
    set_seed(seed)
    augmented = make_dataset(args.dataset, args.data_dir, train=True, augment=True)
    plain = make_dataset(args.dataset, args.data_dir, train=True)
    labels = augmented.targets if args.dataset == "cifar10" else augmented.labels
    training, validation = split_indices(labels, args.validation_fraction, args.split_seed)
    split = {"train": training, "validation": validation}
    split_hash = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    if not (directory / "split.json").exists():
        save_json(directory / "split.json", {**split, "sha256": split_hash})
    elif json.loads((directory / "split.json").read_text())["sha256"] != split_hash:
        raise ValueError("Dataset split changed")
    generator = torch.Generator().manual_seed(seed)
    kwargs = dict(batch_size=args.batch_size, num_workers=args.workers,
                  pin_memory=device.type == "cuda")
    train_loader = DataLoader(Subset(augmented, training), shuffle=True, generator=generator, **kwargs)
    val_loader = DataLoader(Subset(plain, validation), shuffle=False, **kwargs)
    model = SpikingModel(make_model(args.arch, 10), fold_bn=False).to(device)
    initial_digest = hashlib.sha256()
    for parameter in model.parameters():
        initial_digest.update(parameter.detach().cpu().numpy().tobytes())
    initial_parameter_sha256 = initial_digest.hexdigest()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_epoch, best, bad_epochs = 0, -1., 0
    if existing:
        state = torch.load(existing[-1], map_location="cpu")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        generator.set_state(state["loader_rng"])
        restore_rng(state["rng"], device)
        history = state["history"]
        best_epoch, best, bad_epochs = state["best_epoch"], state["best"], state["bad_epochs"]

    stopped = args.patience > 0 and bad_epochs >= args.patience
    end_epoch = min(args.epochs, args.stop_after_epochs or args.epochs)
    for epoch in range(len(history), end_epoch):
        if stopped:
            break
        rho = epoch_rho(args, epoch)
        metrics = train_epoch(model, train_loader, optimizer, args, device, rho,
                              diagnostics=args.record_diagnostics)
        # Fixed validation streams must not influence subsequent training randomness.
        training_rng = rng_state(device)
        validation_metrics = validate(model, val_loader, args, device,
                                      diagnostics=args.record_diagnostics)
        restore_rng(training_rng, device)
        schedule.step()
        # Clean accuracy can rise while robustness falls. With patience disabled
        # we still track the best robust epoch to compare with the final epoch.
        value = validation_metrics["robust_accuracy"]
        if value > best + args.min_delta:
            best, best_epoch, bad_epochs = value, epoch + 1, 0
        else:
            bad_epochs += 1
        history.append({
            "epoch": epoch + 1, "rho": rho, "seed": seed,
            "dataset": args.dataset, "arch": args.arch, "method": args.method,
            **metrics, **validation_metrics,
        })
        state = {
            "dataset": args.dataset, "arch": args.arch, "method": args.method, "seed": seed,
            "epochs": epoch + 1, "rho": rho, "wrapped_spiking": True,
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": schedule.state_dict(), "rng": rng_state(device),
            "loader_rng": generator.get_state(), "history": history, "training_config": config,
            "best_epoch": best_epoch, "best": best, "bad_epochs": bad_epochs,
            "split_sha256": split_hash,
            "initial_parameter_sha256": initial_parameter_sha256,
            "train_seconds": sum(row["train_seconds"] for row in history),
            "train_gpu_hours": (sum(row["train_seconds"] for row in history) / 3600
                                if device.type == "cuda" else 0.),
        }
        save_tensor(directory / f"epoch{epoch + 1:04d}.pt", state)
        save_csv(directory / f"epoch{epoch + 1:04d}.csv", [history[-1]])
        print(f"{directory.name} epoch={epoch + 1} rho={rho:.5f} "
              f"clean={validation_metrics['clean_accuracy']:.4f} robust={value:.4f} "
              f"train_s={metrics['train_seconds']:.2f}", flush=True)
        stopped = args.patience > 0 and bad_epochs >= args.patience
        if args.benchmark:
            projected = (metrics["train_seconds"] + validation_metrics["validation_seconds"]) * args.epochs / 3600
            print(f"projected_{device.type}_hours={projected:.4f}")
            return

    selected_path = directory / "selected.pt"
    if not selected_path.exists():
        best_state = torch.load(directory / f"epoch{best_epoch:04d}.pt", map_location="cpu")
        selected = {key: best_state[key] for key in (
            "dataset", "arch", "method", "seed", "epochs", "rho", "training_config",
            "split_sha256", "train_seconds", "train_gpu_hours",
        )}
        # Conv2d/Linear replacements retain the original weight and bias names.
        selected["state_dict"] = {
            key.removeprefix("model."): value for key, value in best_state["state_dict"].items()
        }
        selected["wrapped_spiking"] = False
        selected["selection"] = "best robust validation accuracy"
        selected["best_robust_accuracy"] = best
        selected["selection_training_epochs"] = len(history)
        selected["train_seconds"] = sum(row["train_seconds"] for row in history)
        selected["train_gpu_hours"] = (selected["train_seconds"] / 3600
                                       if device.type == "cuda" else 0.)
        save_tensor(selected_path, selected)
    save_json(directory / "completed.json", {
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_checkpoint": f"epoch{best_epoch:04d}.pt", "best_robust_accuracy": best,
        "early_stopped": stopped,
        "schedule_epochs": args.epochs,
        "pilot_stopped": end_epoch < args.epochs,
        "wall_seconds_recorded": sum(r["train_seconds"] + r["validation_seconds"] for r in history),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "svhn"), required=True)
    parser.add_argument("--arch", choices=("resnet18", SMALLCNN_ARCH), default=SMALLCNN_ARCH)
    parser.add_argument("--method", choices=("clean", "fgsm_rs", "pgd", "spiking"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--attack-steps", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=8/255)
    parser.add_argument("--step-size", type=float, default=2/255)
    parser.add_argument("--fgsm-step-size", type=float, default=8/255)
    parser.add_argument("--rho", type=float, default=.02)
    parser.add_argument("--rho-schedule", choices=("constant", "exponential"), default="constant")
    parser.add_argument("--rho-decay", type=float, default=5.)
    parser.add_argument("--validation-fraction", type=float, default=.1)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--validation-seed", type=int, default=17000)
    parser.add_argument("--validation-steps", type=int, default=20)
    parser.add_argument("--validation-restarts", type=int, default=1)
    parser.add_argument("--patience", type=int, default=0, help="0 retains all requested epochs")
    parser.add_argument("--min-delta", type=float, default=0.)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/b_grade"))
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--stop-after-epochs", type=int, default=0,
                        help="pilot cap while retaining the full cosine schedule")
    parser.add_argument("--record-diagnostics", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.validation_fraction < 1
        or min(args.epochs, args.attack_steps, args.validation_steps,
               args.validation_restarts, args.batch_size) < 1
        or min(args.workers, args.patience, args.max_train_batches, args.max_val_batches,
               args.stop_after_epochs) < 0
        or not args.seeds):
        parser.error("Invalid epoch, split, batch, or validation settings")
    if args.rho_schedule == "exponential" and args.epochs < 2:
        parser.error("Exponential decay needs at least two epochs to include both endpoints")
    values = [args.rho, args.min_delta, args.epsilon, args.step_size, args.fgsm_step_size,
              args.rho_decay, args.validation_fraction]
    if (not all(math.isfinite(value) for value in values)
        or min(args.rho, args.min_delta, args.epsilon, args.step_size, args.fgsm_step_size) < 0
        or args.rho_decay <= 0):
        parser.error("Use nonnegative attack values and a positive decay rate")
    if args.lr is None:
        args.lr = .03 if args.dataset == "svhn" else .1
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive")
    for seed in sorted(set(args.seeds)):
        run(args, seed)


if __name__ == "__main__":
    main()
