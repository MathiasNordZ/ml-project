"""Dense and Spiking-PGD share the same pixel update and perturbation bounds."""
# ChatGPT and OpenAI Codex helped adapt the paper's attack and document the update.
# The shared pixel update lets us compare dense PGD with Hou, Gao and Liu's
# activation reuse while keeping the perturbation constraints the same.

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


def _projected_gradient_steps(model, images, labels, epsilon, step_size, steps, random_start):
    """Maximise classification loss within epsilon of each original pixel."""
    clean = images.detach()
    if random_start:
        noise = torch.empty_like(clean).uniform_(-epsilon, epsilon)
        perturbed = clean + noise
    else:
        perturbed = clean.clone()
    perturbed = perturbed.clamp(0, 1)

    for _ in range(steps):
        # Each step needs only the gradient at the current image. Detaching
        # keeps autograd from building a graph through the entire attack.
        perturbed = perturbed.detach().requires_grad_(True)
        loss = F.cross_entropy(model(perturbed), labels)
        # For a fixed model, the sign gives the pixel step that maximises
        # the linearised loss under a per-pixel step limit.
        (input_gradient,) = torch.autograd.grad(loss, perturbed)
        candidate = perturbed.detach() + step_size * input_gradient.sign()

        # Always measure distance from the clean image. Clipping relative to
        # the previous step would let the perturbation grow past epsilon.
        bounded = torch.minimum(candidate, clean + epsilon)
        perturbed = torch.maximum(bounded, clean - epsilon).clamp(0, 1)
    return perturbed.detach()


def pgd(model, x, y, epsilon, step_size, steps, random_start=True):
    """Run dense PGD on images in [0, 1], even when the model supports reuse."""
    model.eval()
    _set_spiking(model, False)
    _reset_spiking(model)
    return _projected_gradient_steps(model, x, y, epsilon, step_size, steps, random_start)


def spiking_pgd(model, x, y, epsilon, step_size, steps, rho, random_start=True):
    """Return adversarial images and the MAC-weighted fraction of dense forwards.

    The upstream wrapper compares layer inputs across iterations of this attack.
    A change below rho allows reuse of the cached output with a surrogate
    backward pass. Clear the cache between attacks, including on failure.
    """
    if not isinstance(model, SpikingModel):
        raise TypeError("Spiking-PGD requires a SpikingModel-wrapped network")
    model.eval()
    model.set_threshold(rho)
    model.set_spiking_state(True)
    # The first pass must use this batch, even if a previous attack used
    # images of exactly the same shape.
    _reset_spiking(model)
    try:
        adversarial = _projected_gradient_steps(model, x, y, epsilon, step_size, steps, random_start)
        # The wrapper calls this "precision". It measures forward work, so
        # 0.25 means the attack used a quarter of the dense forward MACs.
        compute_fraction = model.get_precision()["overall"]
        return adversarial, compute_fraction
    finally:
        model.set_spiking_state(False)
        model.reset_state()
