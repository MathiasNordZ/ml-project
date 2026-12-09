"""Train a clean or adversarial model on CIFAR-10 or SVHN."""

import argparse
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from spiking import SpikingModel
from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import (
    accuracy, ensure_parent, get_device, make_dataset, make_model, set_seed,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    parser.add_argument("--arch", choices=["smallcnn", "resnet18"], default="smallcnn")
    parser.add_argument("--method", choices=["clean", "fgsm_rs", "pgd", "spiking"], default="clean")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output", default="")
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
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    classes = 10
    train_data = make_dataset(args.dataset, args.data_dir, train=True, augment=True)
    test_data = make_dataset(args.dataset, args.data_dir, train=False)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    base_model = make_model(args.arch, classes)
    wrapped = args.method == "spiking"
    model = SpikingModel(base_model, rho=args.rho, fold_bn=False) if wrapped else base_model
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_seconds = 0.0

    for epoch in range(args.epochs):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = correct = seen = 0
        for batch_index, (x, y) in enumerate(train_loader):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            x, y = x.to(device), y.to(device)
            if args.method in {"fgsm_rs", "pgd", "spiking"}:
                # Generate adversarial examples without accumulating parameter gradients.
                model.eval()
                if args.method == "spiking":
                    x_adv, _ = spiking_pgd(model, x, y, args.epsilon, args.step_size,
                                           args.attack_steps, args.rho)
                else:
                    steps = 1 if args.method == "fgsm_rs" else args.attack_steps
                    step = args.epsilon if args.method == "fgsm_rs" else args.step_size
                    x_adv = pgd(model, x, y, args.epsilon, step, steps, random_start=True)
                model.train()
            else:
                x_adv = x

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += logits.detach().argmax(1).eq(y).sum().item()
            seen += y.numel()

        scheduler.step()
        elapsed = time.perf_counter() - epoch_start
        train_seconds += elapsed
        test_accuracy = accuracy(model, test_loader, device, args.max_eval_batches)
        print(f"epoch={epoch + 1}/{args.epochs} loss={loss_sum / max(seen, 1):.4f} "
              f"train_acc={correct / max(seen, 1):.4f} test_acc={test_accuracy:.4f} "
              f"epoch_seconds={elapsed:.1f}")

    output = args.output or (
        f"./checkpoints/{args.dataset}_{args.arch}_{args.method}_seed{args.seed}.pt"
    )
    ensure_parent(output)
    torch.save({
        "dataset": args.dataset,
        "arch": args.arch,
        "method": args.method,
        "seed": args.seed,
        "epochs": args.epochs,
        "rho": args.rho,
        "wrapped_spiking": wrapped,
        "train_seconds": train_seconds,
        "state_dict": model.state_dict(),
    }, output)
    print(f"Saved checkpoint: {output}")


if __name__ == "__main__":
    main()
