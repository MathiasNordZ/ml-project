"""Train paired SmallCNN models and evaluate their best and final checkpoints."""
# OpenAI Codex adapted run metadata for ZIP extraction and checked the report
# workflow. Rebuilding replaces derived files, so use a copy under reproductions/.

import fcntl
import hashlib
import json
import shlex
import signal
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path

import pandas as pd
import torch

# These existing script modules use sibling imports.
SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from full_reproduction import (
    ROOT,
    TEST_SIZE,
    input_inventory,
    runtime,
    source_inventory,
    utc,
    write_json,
)
from run_project import git_metadata
from verify_snapshot import sha256

from portfolio.common import load_checkpoint_model, make_dataset

from .config import DATASETS, arguments, plan, settings
from .evaluate import TEST_SEED, evaluate
from .training import Partition, directory, fit


def read(path):
    value = json.loads(path.read_text())
    json.dumps(value, allow_nan=False)
    return value


def require(path, value):
    """Save a run setting once and reject changes when resuming."""
    json.dumps(value, allow_nan=False)
    if not path.exists():
        write_json(path, value)
    elif read(path) != value:
        raise ValueError(f"Changed {path}. Choose a fresh output.")


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


@contextmanager
def locked(root):
    if root.is_relative_to(ROOT) and root.parent != ROOT / "reproductions":
        raise ValueError("Choose a direct child of reproductions/ or a new external directory")
    root.mkdir(parents=True, exist_ok=True)
    if (
        any(p.name not in {".b.lock", "configuration.json.tmp"} for p in root.iterdir())
        and not (root / "configuration.json").is_file()
    ):
        raise ValueError("Refusing an unowned directory")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Unexpected symbolic link in run")
    if (root / "configuration.json").exists() and read(root / "configuration.json").get(
        "protocol"
    ) != "B1":
        raise ValueError("Not an adversarial training run")
    with (root / ".b.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def timings(root):
    rows = [read(p) for p in sorted((root / "state").glob("attempt*.json"))]
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame["allocated_gpu_hours"] = frame.seconds.where(frame.gpu, 0.0) / 3600
    atomic_text(root / "timings.csv", frame.to_csv(index=False))
    hours = sum((r.get("seconds") or 0) / 3600 for r in rows if r["gpu"])
    totals = frame.groupby("kind").seconds.sum().to_string()
    atomic_text(
        root / "compute_report.md",
        f"# Adversarial training compute\n\nRecorded allocated GPU hours {hours:.5f}. "
        f"Unknown interruptions {sum('seconds' not in r for r in rows)}. "
        "Includes timed attempts and failed jobs. Excludes CPU reporting, "
        "initial data checks and unknown interruption intervals.\n\n"
        f"Attempt wall seconds by phase\n\n```\n{totals}\n```\n",
    )


class Tee:
    def __init__(self, log):
        self.log = log
        self.console = sys.stdout

    def write(self, text):
        self.log.write(text)
        self.console.write(text)

    def flush(self):
        self.log.flush()
        self.console.flush()


def result(root, key, verify_files=True):
    record = read(root / "state" / (key + ".json"))
    path = root / "raw" / (key + ".json")
    if record["sha256"] != sha256(path):
        raise ValueError(f"Corrupt result {key}")
    if verify_files:
        for name, digest in record["files"].items():
            if sha256(root / name) != digest:
                raise ValueError(f"Corrupt checkpoint artifact {name}")
    return read(path)


def task(root, key, kind, device, work, folder=None, inputs=None):
    """Return a verified result for matching inputs or time a new attempt at work.

    A receipt binds the raw result to its input and output hashes. An attempt
    log alone does not establish completion after an interruption.
    """
    receipt = root / "state" / (key + ".json")
    path = root / "raw" / (key + ".json")
    if receipt.exists():
        if read(receipt)["inputs"] != inputs:
            raise ValueError(f"Changed dependencies for {key}")
        value = result(root, key)
        print(f"Verified and reused {key}", flush=True)
        return value
    attempt = root / "state" / f"attempt_{time.time_ns()}_{key}.json"
    started = time.perf_counter()
    info = dict(job=key, kind=kind, started=utc(), status="interrupted", gpu=device.type == "cuda")
    write_json(attempt, info)
    print(f"Running {key}", flush=True)
    try:
        with (root / "logs" / (key + ".log")).open("a", buffering=1) as log:
            tee = Tee(log)
            with redirect_stdout(tee), redirect_stderr(tee):
                try:
                    value = work()
                    json.dumps(value, allow_nan=False)
                    write_json(path, value)
                    files = (
                        {str(p.relative_to(root)): sha256(p) for p in folder.iterdir() if p.is_file()}
                        if folder
                        else {}
                    )
                    write_json(receipt, dict(sha256=sha256(path), files=files, inputs=inputs))
                except BaseException:
                    traceback.print_exc()
                    raise
        info["status"] = "completed"
        return value
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        info.update(seconds=time.perf_counter() - started, ended=utc())
        write_json(attempt, info)
        timings(root)


def evaluate_checkpoint(path, device, data, args, rho, unit):
    model, _ = load_checkpoint_model(path, device)
    return evaluate(model, data, args, device, rho, unit, args.max_val_batches)


def pipeline(root, cfg, jobs):
    device = torch.device(cfg["runtime"]["device"])
    partitions, diagnostics = {}, {}
    for name in DATASETS:
        args = arguments(root, cfg, dict(dataset=name, method="spiking"))
        partition = Partition(args)
        partitions[name] = partition
        train_digest = hashlib.sha256(partition.data.data.tobytes())
        labels = partition.data.targets if name == "cifar10" else partition.data.labels
        train_digest.update(torch.as_tensor(labels).numpy().tobytes())
        require(root / "state" / f"input_{name}.json", dict(sha256=train_digest.hexdigest()))
        probe = task(
            root, "probe_" + name, "calibration", device, partial(partition.diagnose, args, device)
        )
        diagnostics[name] = probe
        if partition.digest != probe["split"]:
            raise ValueError("Training partition changed")
        print(f"{name} calibration {probe}", flush=True)
    if cfg["mode"] == "calibrate":
        return

    test_sets = {
        name: make_dataset(name, cfg["training"]["data_dir"], train=False)
        for name in DATASETS
    }
    for name, data in test_sets.items():
        if len(data) != TEST_SIZE[name]:
            raise ValueError(f"Unexpected {name} test size")
    require(root / "data_hashes.json", input_inventory(ROOT / cfg["training"]["data_dir"]))
    # Compare training methods in pairs. A different initialisation or
    # validation split would confound the effect of the training attack.
    initial_weights = {}
    started = time.perf_counter()
    new_training_jobs = 0
    for index, job in enumerate(jobs, 1):
        name, seed, key = job["dataset"], job["seed"], job["id"]
        args = arguments(root, cfg, job)
        folder = directory(args, seed)
        macs_per_forward = diagnostics[name]["unit_macs"]
        if not (root / "state" / ("train_" + key + ".json")).exists():
            new_training_jobs += 1
        trained = task(
            root,
            "train_" + key,
            "training",
            device,
            partial(fit, args, seed, partitions[name], macs_per_forward, device),
            folder,
        )
        if (
            initial_weights.setdefault((name, seed), trained["initial"]) != trained["initial"]
            or trained["split"] != partitions[name].digest
        ):
            raise ValueError("Mismatched paired initialization or partition")
        # The final epoch can also win on validation. Keep both labels in
        # the report, but evaluate each set of weights only once.
        epoch_by_weights, roles = {}, {}
        for role in ("best", "final"):
            epoch = trained[role]
            path = folder / f"epoch{epoch:04d}.pt"
            state = torch.load(path, map_location="cpu")
            # Hash tensor contents, independent of optimizer state and epoch.
            digest = hashlib.sha256()
            for tensor in state["state_dict"].values():
                digest.update(tensor.numpy().tobytes())
            weights_hash = digest.hexdigest()
            roles[role] = epoch_by_weights.setdefault(weights_hash, epoch)
            if role == "final" and roles[role] == roles["best"]:
                continue

            score = partial(
                evaluate_checkpoint, path, device, test_sets[name], args, cfg["eval_rho"], macs_per_forward
            )

            task(root, f"eval_{key}_{epoch}", "evaluation", device, score, inputs=weights_hash)
        require(root / "state" / ("roles_" + key + ".json"), roles)
        remaining = sum(
            not (root / "state" / ("train_" + j["id"] + ".json")).exists() for j in jobs[index:]
        )
        eta = (time.perf_counter() - started) * remaining / max(new_training_jobs, 1) / 3600
        print(f"[{index}/{len(jobs)}] {key} rough remaining {eta:.2f} h", flush=True)


def execute(root, options, report):
    from .report import rebuild

    if (
        options.mode == "full"
        and options.output is None
        and (
            options.seeds != list(range(5))
            or options.patience
            or options.attack_steps != 20
            or options.rho_schedule != "constant"
            or options.rho != 0.02
            or options.eval_rho != 0.02
        )
    ):
        # Custom protocols get their own repeatable destinations.
        suffix = hashlib.sha256(
            str(
                (
                    options.seeds,
                    options.patience,
                    options.attack_steps,
                    options.rho_schedule,
                    options.rho,
                    options.eval_rho,
                )
            ).encode()
        ).hexdigest()[:10]
        root = root.with_name(root.name + "_" + suffix)
    # Resolve older default runs only after adding any protocol-specific suffix.
    if options.output is None and not root.exists():
        legacy = root.with_name(root.name.replace("adversarial_training", "b_level_v1", 1))
        if (legacy / "configuration.json").is_file():
            root = legacy
    if report and not (root / "configuration.json").exists():
        raise ValueError("Missing adversarial training run")
    with locked(root):
        if report:
            return rebuild(root, read(root / "configuration.json"), read(root / "plan.json"))
        observed = runtime(options.device)
        if observed["device"].startswith("cuda"):
            torch.cuda.set_device(observed["device"])
        cfg = dict(
            protocol="B1",
            mode=options.mode,
            seeds=options.seeds,
            runtime=observed,
            training=settings(options, options.mode, observed["device"]),
            optimizer="SGD",
            momentum=0.9,
            weight_decay=0.0005,
            schedule="cosine",
            eval_rho=options.eval_rho,
            test_seed=TEST_SEED,
            test_steps=20,
            sources=source_inventory(),
        )
        test_file = "tests/test_adversarial_training.py"
        if (ROOT / test_file).exists():
            cfg["sources"][test_file] = sha256(ROOT / test_file)
        require(root / "configuration.json", cfg)
        for d in ("raw", "logs", "state", "checkpoints"):
            (root / d).mkdir(exist_ok=True)
        jobs = plan(options.seeds) if options.mode != "calibrate" else []
        require(root / "plan.json", jobs)
        if not (root / "git_head.txt").exists() or not (root / "environment_freeze.txt").exists():
            head, status = git_metadata()
            atomic_text(root / "git_head.txt", head)
            atomic_text(root / "git_status.txt", status)
            atomic_text(
                root / "environment_freeze.txt",
                "".join(f"{k}=={v}\n" for k, v in sorted(observed["packages"].items())),
            )
        with (root / "commands.txt").open("a") as stream:
            print(shlex.join([sys.executable, *sys.argv]), file=stream)
        print(f"Adversarial training {options.mode} at {root}, {len(jobs)} training jobs", flush=True)
        if options.plan_only:
            return

        def terminate(*_):
            raise KeyboardInterrupt("SIGTERM")

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            run_experiment(root, options, observed, cfg, jobs)
        finally:
            signal.signal(signal.SIGTERM, previous)


def run_experiment(root, options, observed, cfg, jobs):
    from .report import rebuild

    if observed["device"] == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    pipeline(root, cfg, jobs)
    if jobs:
        if options.mode == "smoke":
            # Repeat the smoke run to catch jobs that silently rerun on resume.
            attempts = list((root / "state").glob("attempt*"))
            pipeline(root, cfg, jobs)
            if len(attempts) != len(list((root / "state").glob("attempt*"))):
                raise ValueError("Smoke resume repeated work")
        rebuild(root, cfg, jobs)
    require(root / "completed.json", dict(jobs=len(jobs), mode=options.mode))
