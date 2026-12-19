"""Train a clean or adversarial model on CIFAR-10 or SVHN."""

import argparse
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from spiking import SpikingModel
from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import (
    SMALLCNN_ARCH, accuracy, get_device, make_dataset, make_model, set_seed,
)


def save_checkpoint(path, checkpoint):
    """Publish the checkpoint only after torch.save finishes writing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_state(path, config, *, completed=False):
    """Allow completed weights to travel across devices.

    Resuming mid-training also restores the optimiser and random streams,
    so the runtime settings must still match the original run.
    """
    checkpoint = torch.load(path, map_location="cpu")
    stored = checkpoint.get("training_config", {})
    keys = config.keys() - {"device", "hardware", "torch"} if completed else config.keys()
    if any(stored.get(key) != config[key] for key in keys):
        raise ValueError(f"{path} has a different training configuration")
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    parser.add_argument("--arch", choices=["smallcnn", "smallcnn3", SMALLCNN_ARCH, "resnet18"],
                        default="smallcnn")
    parser.add_argument("--method", choices=["clean", "fgsm_rs", "pgd", "spiking"], default="clean")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output", default="")
    parser.add_argument("--reuse-from", default="",
                        help="reuse a completed checkpoint if its training configuration matches")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--step-size", type=float, default=2 / 255)
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--rho", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-batches", type=int, default=0,
                        help="debug/runtime cap; 0 uses the full training split")
    parser.add_argument("--max-eval-batches", type=int, default=0,
                        help="runtime cap; 0 evaluates the full test split")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="save epoch progress and skip a compatible completed checkpoint")
    mode.add_argument("--benchmark", action="store_true",
                      help="time one training epoch and project the requested run length")
    args = parser.parse_args()
    if min(args.epochs, args.attack_steps, args.batch_size) < 1:
        parser.error("epochs, attack steps, and batch size must be positive")
    if min(args.workers, args.max_train_batches, args.max_eval_batches) < 0:
        parser.error("workers and batch caps must be nonnegative")

    device = get_device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    checkpoint_dir = Path("checkpoints")
    if args.arch == SMALLCNN_ARCH:
        checkpoint_dir /= SMALLCNN_ARCH
    output = Path(args.output) if args.output else checkpoint_dir / (
        f"{args.dataset}_{args.arch}_{args.method}_seed{args.seed}.pt"
    )
    # The .resume file holds the last complete epoch until the final weights are saved.
    resume_path = output.with_suffix(output.suffix + ".resume")
    config = {
        key: value for key, value in vars(args).items()
        if key not in {"output", "resume", "benchmark", "device", "data_dir", "reuse_from"}
    }
    config.update(device=device.type, hardware=hardware, torch=str(torch.__version__),
                  data_dir=str(Path(args.data_dir).resolve()))
    if args.resume and output.exists():
        load_training_state(output, config, completed=True)
        print(f"Skipping completed checkpoint: {output}")
        return
    if not output.exists() and args.reuse_from and Path(args.reuse_from).is_file():
        try:
            checkpoint = load_training_state(args.reuse_from, config, completed=True)
        except ValueError:
            print(f"Training configuration differs from {args.reuse_from}. Starting a new run.")
        else:
            checkpoint["reused_from"] = str(Path(args.reuse_from).resolve())
            save_checkpoint(output, checkpoint)
            print(f"Reused compatible checkpoint: {args.reuse_from} -> {output}")
            return

    set_seed(args.seed)
    classes = 10
    train_data = make_dataset(args.dataset, args.data_dir, train=True, augment=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    if not args.benchmark:
        test_data = make_dataset(args.dataset, args.data_dir, train=False)
        test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.workers, pin_memory=device.type == "cuda")

    base_model = make_model(args.arch, classes)
    use_spiking = args.method == "spiking"
    model = SpikingModel(base_model, rho=args.rho, fold_bn=False) if use_spiking else base_model
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch = 0
    train_seconds = 0.0
    if args.resume and resume_path.exists():
        checkpoint = load_training_state(resume_path, config)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["completed_epochs"]
        train_seconds = checkpoint["train_seconds"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        print(f"Resuming {output} after epoch {start_epoch}")

    for epoch in range(start_epoch, 1 if args.benchmark else args.epochs):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = correct = seen = 0
        for batch_index, (x, y) in enumerate(train_loader):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            if args.method in {"fgsm_rs", "pgd", "spiking"}:
                # Freeze BatchNorm during the attack. Only the training pass
                # below should update its running statistics for this batch.
                model.eval()
                if args.method == "spiking":
                    training_images, _ = spiking_pgd(
                        model, x, y, args.epsilon, args.step_size, args.attack_steps, args.rho
                    )
                else:
                    steps = 1 if args.method == "fgsm_rs" else args.attack_steps
                    step = args.epsilon if args.method == "fgsm_rs" else args.step_size
                    training_images = pgd(model, x, y, args.epsilon, step, steps, random_start=True)
                model.train()
            else:
                training_images = x

            optimizer.zero_grad(set_to_none=True)
            logits = model(training_images)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += logits.detach().argmax(1).eq(y).sum().item()
            seen += y.numel()

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - epoch_start
        train_seconds += elapsed
        if args.benchmark:
            projected = elapsed * args.epochs / 3600
            unit = "projected_gpu_hours" if device.type == "cuda" else "projected_cpu_hours"
            print(f"{args.dataset} {args.method} seed={args.seed} examples={seen} "
                  f"epoch_seconds={elapsed:.3f} projected_epochs={args.epochs} {unit}={projected:.4f}")
            return

        test_accuracy = accuracy(model, test_loader, device, args.max_eval_batches)
        print(f"epoch={epoch + 1}/{args.epochs} loss={loss_sum / max(seen, 1):.4f} "
              f"train_acc={correct / max(seen, 1):.4f} test_acc={test_accuracy:.4f} "
              f"epoch_seconds={elapsed:.1f}")
        if args.resume:
            save_checkpoint(resume_path, {
                "training_config": config,
                "completed_epochs": epoch + 1,
                "train_seconds": train_seconds,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                # Current transforms, shuffled loaders, and attacks use Torch RNG.
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            })

    save_checkpoint(output, {
        "dataset": args.dataset,
        "arch": args.arch,
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "rho": args.rho,
        "wrapped_spiking": use_spiking,
        "train_seconds": train_seconds,
        "train_gpu_hours": train_seconds / 3600 if device.type == "cuda" else 0.0,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_config": config,
        "state_dict": model.state_dict(),
    })
    if args.resume:
        resume_path.unlink(missing_ok=True)
    print(f"Saved checkpoint: {output}")


if __name__ == "__main__":
    main()
