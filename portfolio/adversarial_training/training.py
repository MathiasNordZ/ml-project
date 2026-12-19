"""Adversarial training adapters around the existing immutable epoch trainer."""
# OpenAI Codex reviewed how this extension reuses the validation trainer.
# Checking the split and epoch receipts protects comparisons after a restart.

import hashlib
import json
from copy import copy
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from portfolio.advanced import train
from portfolio.advanced.common import save_json, save_tensor
from portfolio.check_training import check_model
from portfolio.common import load_checkpoint_model, make_dataset
from scripts.verify_snapshot import sha256

from .evaluate import calibrate


class Partition:
    def __init__(self, args):
        self.data = make_dataset(args.dataset, args.data_dir, train=True)
        labels = torch.as_tensor(self.data.targets if args.dataset == "cifar10" else self.data.labels)
        indices, validation = train.split_indices(labels, args.validation_fraction, args.split_seed)
        split = dict(train=indices, validation=validation)
        self.digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        self.baseline = float(torch.bincount(labels[indices]).max()) / len(indices)
        self.probe = next(iter(DataLoader(Subset(self.data, indices), args.batch_size)))
        self.sizes = len(indices), len(validation)

    def dataset(self, dataset, root, train, augment=False):
        if not train:
            raise ValueError("Test access in training")
        if not augment:
            return self.data
        if dataset == "cifar10":
            return make_dataset(dataset, root, train=True, augment=True)
        data = copy(self.data)
        data.transform = transforms.Compose(
            [transforms.RandomCrop(32, padding=2), transforms.ToTensor()]
        )
        return data

    def diagnose(self, args, device):
        return dict(
            calibrate(args, self.probe, device),
            split=self.digest,
            training_size=self.sizes[0],
            validation_size=self.sizes[1],
        )


def directory(args, seed):
    return args.output / f"{args.dataset}_{args.arch}_{args.method}_{args.rho_schedule}_seed{seed}"


def verify(state, args, seed, partition):
    from train_guard import assess

    history = state["history"]
    if (
        state["split_sha256"] != partition.digest
        or state["seed"] != seed
        or state["method"] != args.method
        or state["dataset"] != args.dataset
        or state["epochs"] != len(history)
        or len(history) > args.epochs
    ):
        raise ValueError("Checkpoint identity mismatch")
    json.dumps(history, allow_nan=False)
    for group in [state["state_dict"], *state["optimizer"]["state"].values()]:
        if any(not v.isfinite().all() for v in group.values() if torch.is_tensor(v)):
            raise ValueError("Nonfinite checkpoint")
    records = [
        dict(epoch=r["epoch"], loss=r["train_loss"], train_accuracy=r["train_accuracy"]) for r in history
    ]
    status, reason = assess(records, partition.baseline)
    if status == "failed":
        raise ValueError(reason)
    if reason:
        print(reason)


def fit(args, seed, partition, unit, device):
    folder = directory(args, seed)
    existing = sorted(folder.glob("epoch*.pt"))

    def seal(path):
        receipt = path.with_suffix(".sha256.json")
        value = dict(sha256=sha256(path))
        if not receipt.exists():
            save_json(receipt, value)
        elif json.loads(receipt.read_text()) != value:
            raise ValueError(f"Epoch hash mismatch {path}")

    for i, path in enumerate(existing, 1):
        if path.name != f"epoch{i:04d}.pt":
            raise ValueError("Missing intermediate epoch")
        state = torch.load(path, map_location="cpu")
        verify(state, args, seed, partition)
        seal(path)
        csv = path.with_suffix(".csv")
        if not csv.exists():
            train.save_csv(csv, [state["history"][-1]])

    def checked_save(path, state):
        save_tensor(path, state)
        if "history" in state:
            seal(path)
            verify(state, args, seed, partition)

    # Single-process driver. Restore both trainer bindings even on interruption.
    with (
        patch.object(train, "make_dataset", partition.dataset),
        patch.object(train, "save_tensor", checked_save),
    ):
        train.run(args, seed)

    done = json.loads((folder / "completed.json").read_text())
    n = done["epochs_completed"]
    if n != args.epochs and not (args.patience and done["early_stopped"]):
        raise ValueError("Incomplete trajectory")
    final = folder / f"epoch{n:04d}.pt"
    state = torch.load(final, map_location="cpu")
    verify(state, args, seed, partition)
    history = state["history"]
    best = max(history, key=lambda r: r["robust_accuracy"])["epoch"]
    if best != done["best_epoch"] or len(history) != n:
        raise ValueError("Checkpoint selection mismatch")
    steps = 1 if args.method == "fgsm_rs" else args.attack_steps
    lr = args.lr
    for i, row in enumerate(history, 1):
        if row["epoch"] != i or not 0 <= row["robust_accuracy"] <= row["clean_accuracy"] <= 1:
            raise ValueError("Invalid validation history")
        row["lr"] = lr
        epoch = torch.load(folder / f"epoch{i:04d}.pt", map_location="cpu")
        lr = epoch["optimizer"]["param_groups"][0]["lr"]
        forward = row["training_examples"] * unit
        row["attack_macs"] = row["train_forward_macs"] - forward
        fraction = row["attack_macs"] / (forward * steps)
        row["attack_fraction"] = fraction
        if (
            not 0 < fraction <= 1
            or (args.method != "spiking" and fraction != 1)
            or row["validation_forward_macs"] != unit * row["validation_examples"] * 22
            or (
                not args.max_train_batches
                and (row["training_examples"], row["validation_examples"]) != partition.sizes
            )
        ):
            raise ValueError("Training coverage or MAC mismatch")
    fraction = sum(h["attack_macs"] for h in history) / sum(
        h["training_examples"] * unit * steps for h in history
    )
    if args.method == "spiking" and (fraction >= 0.98 or fraction <= 1 / steps + 1e-6):
        print(f"WARNING: extreme attack MAC fraction {fraction:.5f}")
    health = {}
    for e in {best, n}:
        model, checkpoint = load_checkpoint_model(folder / f"epoch{e:04d}.pt", device)
        if e == best:
            plain, _ = load_checkpoint_model(folder / "selected.pt", device)
            for name, value in plain.state_dict().items():
                torch.testing.assert_close(
                    value, checkpoint["state_dict"]["model." + name], atol=0, rtol=0
                )
        if not args.max_train_batches:
            health[e] = check_model(model, *(v.to(device) for v in partition.probe))
    return dict(
        history=history,
        best=best,
        final=n,
        health=health,
        initial=state["initial_parameter_sha256"],
        split=state["split_sha256"],
    )
