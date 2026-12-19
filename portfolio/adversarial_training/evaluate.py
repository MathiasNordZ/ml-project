"""Paired attacks with measured layer work and ordinary full scoring."""
# OpenAI Codex clarified the training study's scoring rule below. It requires
# clean correctness as well as survival of the attack, unlike the main study.

import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from portfolio.advanced import train
from portfolio.advanced.common import forward_counter, full_forward_macs
from portfolio.attacks import pgd, spiking_pgd
from portfolio.common import SMALLCNN_ARCH, make_model, set_seed
from portfolio.evaluate_attacks import seed_attack, synchronize
from spiking import SpikingModel

TEST_SEED = 48000


def check_inputs(x, adv, epsilon):
    if not ((adv >= 0) & (adv <= 1) & ((adv - x).abs() <= epsilon + 1e-6)).all():
        raise ValueError("Nonfinite or out-of-bounds adversarial input")


@torch.no_grad()
def score(model, x):
    model.eval()
    # Score both attacks with a fresh dense forward so a stale activation
    # cannot change the prediction used to judge the attack.
    model.set_spiking_state(False)
    model.reset_state()
    logits = model(x)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite logits")
    return logits


def attack(model, x, y, args, steps, rho, seed, batch):
    seed_attack(seed, batch)
    params = model, x, y, args.epsilon, args.step_size, steps
    with forward_counter(model) as cost:
        adv = pgd(*params) if rho is None else spiking_pgd(*params, rho)[0]
    check_inputs(x, adv, args.epsilon)
    return adv, cost["forward_macs"]


def calibrate(args, probe, device):
    """Warm a disposable model with four updates, using only training indices."""
    set_seed(0)
    model = SpikingModel(make_model(SMALLCNN_ARCH, 10), fold_bn=False).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    x, y = (v.to(device) for v in probe)
    warm = type(args)(**{**vars(args), "method": "fgsm_rs", "max_train_batches": 0})
    train.train_epoch(model, [(x, y)] * 4, opt, warm, device, args.rho)
    unit = full_forward_macs(model, x[:1])
    start, _ = attack(model, x, y, args, 0, None, 9000, 0)
    ref, dense = attack(model, x, y, args, args.attack_steps, None, 9000, 0)
    adv, used = attack(model, x, y, args, args.attack_steps, args.rho, 9000, 0)
    if dense != len(y) * unit * args.attack_steps or not 0 < used <= dense:
        raise ValueError("Calibration MAC accounting mismatch")
    initial, reference, actual = [F.cross_entropy(score(model, v), y).item() for v in (start, ref, adv)]
    warnings = []
    if used / dense >= 0.98:
        warnings.append("Negligible forward savings")
    if used == unit * len(y) and args.attack_steps > 1:
        warnings.append("Only initial forward executed")
    if actual <= initial or actual - initial < 0.1 * (reference - initial):
        warnings.append("Weak or degenerate attack loss gain")
    return dict(
        unit_macs=unit,
        rho=args.rho,
        fraction=used / dense,
        examples=len(y),
        random_loss=initial,
        pgd_loss=reference,
        spiking_loss=actual,
        warnings=warnings,
    )


def evaluate(model, data, args, device, rho, unit, limit):
    """Return accuracies, elapsed time and attack MACs for up to limit batches.

    Zero requests the full split. Both attacks share a random start per batch.
    Robust accuracy counts examples correct both before and after attack,
    divided by all evaluated examples. Scoring forwards are outside attack MACs.
    """
    count = min(len(data), limit * args.batch_size) if limit else len(data)
    loader = DataLoader(
        Subset(data, range(count)), batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )
    synchronize(device)
    started = time.perf_counter()
    seen = 0
    correct = dict(clean=0, pgd=0, spiking=0)
    macs = dict(pgd=0, spiking=0)
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        check_inputs(x, x, 0)
        clean = score(model, x)
        ok = clean.argmax(1).eq(y)
        correct["clean"] += int(ok.sum())
        for name, threshold in (("pgd", None), ("spiking", rho)):
            adv, used = attack(model, x, y, args, 20, threshold, TEST_SEED, i)
            correct[name] += int((ok & score(model, adv).argmax(1).eq(y)).sum())
            macs[name] += used
        if i == 0:
            torch.testing.assert_close(score(model, x), clean)
        seen += len(y)
    synchronize(device)
    if seen != count or macs["pgd"] != unit * count * 20 or not 0 < macs["spiking"] <= macs["pgd"]:
        raise ValueError("Evaluation coverage or MAC mismatch")
    return dict(
        examples=seen,
        rho=rho,
        seconds=time.perf_counter() - started,
        fraction=macs["spiking"] / macs["pgd"],
        attack_macs=macs,
        **{key: value / seen for key, value in correct.items()},
    )
