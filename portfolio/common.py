"""Shared dataset, model, checkpoint, and reproducibility helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from models import resnet18
from spiking import SpikingModel


SMALLCNN_ARCH = "smallcnn_flat"


class LegacySmallCNN(nn.Module):
    """Compact 32x32 image classifier used for fast training comparisons."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


class SmallCNN(nn.Module):
    """Three-convolution classifier for 32-by-32 images."""

    def __init__(self, num_classes: int = 10, *, flatten_head: bool = False):
        super().__init__()
        layers = []
        for in_channels, channels in ((3, 32), (32, 64), (64, 128)):
            layers.extend([
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        if not flatten_head:
            layers.append(nn.AdaptiveAvgPool2d(1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(128 * 4 * 4 if flatten_head else 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_dataset(dataset: str, root: str, train: bool, augment: bool = False):
    """Load CIFAR-10 or SVHN as float tensors in [0, 1]."""
    ops = []
    if augment and dataset == "cifar10":
        ops.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    ops.append(transforms.ToTensor())
    transform = transforms.Compose(ops)

    if dataset == "cifar10":
        return torchvision.datasets.CIFAR10(
            root=root, train=train, download=True, transform=transform
        )
    if dataset == "svhn":
        # SVHN calls its training split "train" and has no separate test transform.
        return torchvision.datasets.SVHN(
            root=root, split="train" if train else "test", download=True,
            transform=transform,
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def make_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "smallcnn":
        return LegacySmallCNN(num_classes)
    if arch == "smallcnn3":
        return SmallCNN(num_classes)
    if arch == SMALLCNN_ARCH:
        return SmallCNN(num_classes, flatten_head=True)
    if arch == "resnet18":
        return resnet18(num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")


def load_checkpoint_model(path: str, device: torch.device):
    """Rebuild a model from this scaffold's checkpoint format."""
    checkpoint = torch.load(path, map_location=device)
    dataset = checkpoint["dataset"]
    arch = checkpoint["arch"]
    classes = 10  # Both CIFAR-10 and SVHN have ten classes.
    model = make_model(arch, classes)
    if checkpoint.get("wrapped_spiking", False):
        model = SpikingModel(model, rho=checkpoint.get("rho", 0.02), fold_bn=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.model if isinstance(model, SpikingModel) else model


def accuracy(model: nn.Module, loader, device: torch.device, max_batches: int = 0) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch_index, (x, y) in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            correct += model(x).argmax(1).eq(y).sum().item()
            total += y.numel()
    return correct / max(total, 1)


def ensure_parent(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
