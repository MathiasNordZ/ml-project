"""Compare same-input gradients using the existing attack and an exact model."""
# OpenAI Codex documented this diagnostic extension. Comparing both gradients
# at one input isolates cache effects from differences in attack trajectories.
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F

from spiking.spiking_layer import SpikingModule


@contextmanager
def deterministic_gradients(device):
    """Select repeatable cuDNN kernels locally; restore caller flags on exit.

    This changes kernel selection, not the attack update or cache algorithm.
    Keep this around warm-up, ordinary timing and tracing alike.
    """
    if device.type != 'cuda':
        yield
        return
    with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
        yield


def compare_gradients(cached, exact):
    """Compare cached and exact input gradients at the same perturbed images.

    Flatten each image separately. The normalised dot product measures direction
    and is undefined for zero vectors. Relative L2 error uses the exact norm
    as its reference and also captures differences in magnitude.
    """
    cached_flat = cached.detach().flatten(1)
    exact_flat = exact.detach().flatten(1)
    cached_norm = cached_flat.norm(dim=1)
    exact_norm = exact_flat.norm(dim=1)
    dot_product = (cached_flat * exact_flat).sum(1)
    cosine = dot_product / (cached_norm * exact_norm).clamp_min(1e-30)
    # A zero gradient has no direction. A cosine of zero would imply that
    # the gradients are perpendicular and bias the average toward zero.
    cosine[(cached_norm == 0) | (exact_norm == 0)] = float("nan")
    return dict(
        cosine=cosine,
        sign_agreement=(cached_flat.sign() == exact_flat.sign()).float().mean(1),
        cached_l2=cached_norm,
        exact_l2=exact_norm,
        relative_l2_error=(cached_flat - exact_flat).norm(dim=1) / exact_norm.clamp_min(1e-30),
    )


@contextmanager
def observe_gradients(spike, exact_model):
    """Intercept autograd only during a separate, untimed Spiking-PGD pass.

    The original autograd call runs first. The independent plain model evaluates
    the identical leaf input and never accesses the live wrapper or its cache.
    Existing PGD projection, random starts and cache updates remain unchanged.
    """
    original = torch.autograd.grad
    rows = []
    layers = []
    current = {}

    def capture(_module, inputs):
        current['input'] = inputs[0]

    hook = spike.register_forward_pre_hook(capture)

    def measured(outputs, inputs, *args, **kwargs):
        result = original(outputs, inputs, *args, **kwargs)
        if inputs is current.get('input'):
            # Recompute at the cached attack's current image. A separate PGD
            # trajectory could change the gradient simply by moving elsewhere.
            x = inputs.detach().requires_grad_(True)
            reference_loss = F.cross_entropy(exact_model(x), measured.labels)
            (exact,) = original(reference_loss, x)
            metrics = compare_gradients(result[0], exact)
            step = len(rows)
            rows.append({name: value.cpu() for name, value in metrics.items()})
            for name, layer in spike.named_modules():
                if isinstance(layer, SpikingModule):
                    layers.append(dict(step=step, layer=name,
                                       recomputed=layer.precision_list[-1]))
        return result

    measured.labels = None
    try:
        with patch.object(torch.autograd, 'grad', measured):
            yield rows, layers, measured
    finally:
        hook.remove()


def check_replay(reference, traced, repeat):
    """Audit replay disagreement; a different plain replay proves non-repeatability.

    This check says nothing about the exact/cached pairing: those gradients are
    always compared at the same input inside observe_gradients.
    """
    difference = float((reference - traced).abs().max())
    mismatch = not torch.allclose(reference, traced, atol=1e-6, rtol=0)
    repeated_difference = 0.
    if mismatch:
        repeated = repeat()
        repeated_difference = float((reference - repeated).abs().max())
        if torch.allclose(reference, repeated, atol=1e-6, rtol=0):
            raise ValueError(
                f'Traced replay differs (max abs difference {difference:.6g}) while '
                'the independent ordinary replay agrees. Investigate instrumentation.')
    return dict(trajectory_mismatch=mismatch,
                trajectory_max_abs_difference=difference,
                ordinary_repeat_max_abs_difference=repeated_difference)
