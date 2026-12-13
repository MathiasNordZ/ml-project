"""Reject collapsed checkpoints using a fixed unaugmented training minibatch."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from portfolio.advanced.common import checkpoint_identity, save_json
from portfolio.common import load_checkpoint_model, make_dataset


def check_model(model, x, y):
    model.eval()
    probe = x.detach().requires_grad_()
    logits = model(probe)
    if not logits.isfinite().all():
        raise ValueError("Training produced nonfinite logits")
    gradient = torch.autograd.grad(F.cross_entropy(logits, y), probe)[0]
    counts = torch.bincount(logits.argmax(1), minlength=10)
    result = {
        "examples": len(y),
        "training_sample_accuracy": float(logits.argmax(1).eq(y).float().mean()),
        "prediction_counts": counts.tolist(),
        "predicted_classes": int(counts.gt(0).sum()),
        "input_gradient_abs_sum": float(gradient.abs().sum()),
    }
    if result["predicted_classes"] == 1:
        raise ValueError("Training collapsed to one predicted class. Remaining jobs are stopped.")
    if not gradient.isfinite().all() or result["input_gradient_abs_sum"] == 0:
        raise ValueError("Training produced invalid or zero input gradients. Remaining jobs are stopped.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        model, checkpoint = load_checkpoint_model(args.checkpoint, torch.device("cpu"))
        data = make_dataset(checkpoint["dataset"], args.data_dir, train=True)
        x, y = next(iter(DataLoader(data, batch_size=128, shuffle=False, num_workers=0)))
        result = check_model(model, x, y)
        output = Path(args.checkpoint).with_suffix(".health.json")
        if not output.exists():
            save_json(output, {**checkpoint_identity(args.checkpoint), **result})
        print(f"Training check passed for {args.checkpoint}, "
              f"{result['predicted_classes']} predicted classes, finite nonzero input gradients.")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
