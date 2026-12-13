"""Storage and executed-forward accounting for the advanced experiments."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch

from spiking.spiking_layer import SpikingModule


def publish(path, write):
    """Publish a complete file while preserving any existing destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_tensor(path, value):
    publish(path, lambda temporary: torch.save(value, temporary))


def save_json(path, value):
    publish(path, lambda temporary: temporary.write_text(json.dumps(value, indent=2)))


def save_csv(path, rows):
    publish(path, lambda temporary: pd.DataFrame(rows).to_csv(temporary, index=False))


def configure(directory, spec):
    path = Path(directory) / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError(f"{path} has another configuration. Choose a new output directory.")
    else:
        save_json(path, spec)


def checkpoint_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"checkpoint": str(path), "checkpoint_sha256": digest.hexdigest()}


@contextmanager
def forward_counter(model):
    """Count only Conv2d/Linear forwards that the wrapper actually executes."""
    originals = []
    counts = {"forward_macs": 0, "layer_calls": 0}

    def counted(layer, original):
        def call(inputs, *args, **kwargs):
            counts["forward_macs"] += layer._estimate_macs(inputs)
            counts["layer_calls"] += 1
            return original(inputs, *args, **kwargs)
        return call

    try:
        for layer in model.modules():
            if isinstance(layer, SpikingModule):
                original = layer.fwd_func
                originals.append((layer, original))
                layer.fwd_func = counted(layer, original)
        if not originals:
            raise ValueError("Forward accounting requires a SpikingModel")
        yield counts
    finally:
        for layer, original in originals:
            layer.fwd_func = original


def full_forward_macs(model, x):
    """Measure layer shapes on a full evaluation forward."""
    model.eval()
    model.set_spiking_state(False)
    model.reset_state()
    with torch.no_grad(), forward_counter(model) as counts:
        model(x)
    return counts["forward_macs"]


def hardware(device):
    return {
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def validate_device(name):
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    return device
