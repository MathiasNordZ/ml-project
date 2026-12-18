"""Frozen training arguments, independent of the trainer CLI defaults."""

from argparse import Namespace
from itertools import product

from portfolio.common import SMALLCNN_ARCH

METHODS = ("fgsm_rs", "pgd", "spiking")
DATASETS = ("cifar10", "svhn")


def plan(seeds=range(5)):
    return [
        dict(dataset=d, method=m, seed=s, id=f"{d}_{m}_{s}")
        for d, s, m in product(DATASETS, seeds, METHODS)
    ]


def settings(options, mode, device):
    limited = mode in ("smoke", "benchmark")
    return dict(
        arch=SMALLCNN_ARCH,
        epochs=2 if limited else 20,
        batch_size=128,
        lr=0.01,
        rho=options.rho,
        rho_schedule=options.rho_schedule,
        rho_decay=5.0,
        attack_steps=options.attack_steps,
        epsilon=8 / 255,
        step_size=2 / 255,
        fgsm_step_size=8 / 255,
        validation_fraction=0.1,
        split_seed=2026,
        validation_seed=17000,
        validation_steps=20,
        validation_restarts=1,
        patience=options.patience,
        min_delta=0.0,
        workers=options.workers,
        data_dir=str(options.data_dir.resolve()),
        device=device,
        max_train_batches={"smoke": 1, "benchmark": 16}.get(mode, 0),
        max_val_batches={"smoke": 1, "benchmark": 6}.get(mode, 0),
        benchmark=False,
        stop_after_epochs=0,
        record_diagnostics=False,
    )


def arguments(root, config, job):
    args = Namespace(
        **config["training"], dataset=job["dataset"], method=job["method"], output=root / "checkpoints"
    )
    if args.method == "pgd":
        args.attack_steps = 20
    return args
