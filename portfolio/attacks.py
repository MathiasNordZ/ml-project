"""PGD-family attacks used by the experiment scaffold."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from spiking import SpikingModel


def _set_spiking(model, enabled: bool) -> None:
    if isinstance(model, SpikingModel):
        model.set_spiking_state(enabled)


def _reset_spiking(model) -> None:
    if isinstance(model, SpikingModel):
        model.reset_state()
        model.reset_precision_tracking()


def pgd(model, x, y, epsilon, step_size, steps, random_start=True):
    """L-infinity PGD. Inputs are assumed to be in [0, 1]."""
    model.eval()
    _set_spiking(model, False)
    _reset_spiking(model)
    x0 = x.detach()
    adv = x0 + torch.empty_like(x0).uniform_(-epsilon, epsilon) if random_start else x0.clone()
    adv = adv.clamp(0, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        (grad,) = torch.autograd.grad(loss, adv)
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.maximum(torch.minimum(adv, x0 + epsilon), x0 - epsilon).clamp(0, 1)
    return adv.detach()


def spiking_pgd(model, x, y, epsilon, step_size, steps, rho, random_start=True):
    """Spiking-PGD using the paper checkout's SpikingModel wrapper."""
    if not isinstance(model, SpikingModel):
        raise TypeError("Spiking-PGD requires a SpikingModel-wrapped network")
    model.eval()
    model.set_threshold(rho)
    model.set_spiking_state(True)
    _reset_spiking(model)
    x0 = x.detach()
    adv = x0 + torch.empty_like(x0).uniform_(-epsilon, epsilon) if random_start else x0.clone()
    adv = adv.clamp(0, 1)
    try:
        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)
            loss = F.cross_entropy(model(adv), y)
            (grad,) = torch.autograd.grad(loss, adv)
            adv = adv.detach() + step_size * grad.sign()
            adv = torch.maximum(torch.minimum(adv, x0 + epsilon), x0 - epsilon).clamp(0, 1)
        precision = model.get_precision()["overall"]
    finally:
        model.set_spiking_state(False)
        model.reset_state()
    return adv.detach(), precision
