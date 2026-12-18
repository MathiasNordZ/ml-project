"""Sequential B jobs with immutable results and attempt-level accounting."""

import fcntl
import hashlib
import json
import shlex
import signal
import subprocess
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
        raise ValueError("Not a B run")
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
        f"# B compute\n\nRecorded allocated GPU hours {hours:.5f}. "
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
        part = partitions[name] = Partition(args)
        train_digest = hashlib.sha256(part.data.data.tobytes())
        labels = part.data.targets if name == "cifar10" else part.data.labels
        train_digest.update(torch.as_tensor(labels).numpy().tobytes())
        require(root / "state" / f"input_{name}.json", dict(sha256=train_digest.hexdigest()))
        diag = diagnostics[name] = task(
            root, "probe_" + name, "calibration", device, partial(part.diagnose, args, device)
        )
        if part.digest != diag["split"]:
            raise ValueError("Training partition changed")
        print(f"{name} calibration {diag}", flush=True)
    if cfg["mode"] == "calibrate":
        return

    test = {d: make_dataset(d, cfg["training"]["data_dir"], train=False) for d in DATASETS}
    for d, data in test.items():
        if len(data) != TEST_SIZE[d]:
            raise ValueError(f"Unexpected {d} test size")
    require(root / "data_hashes.json", input_inventory(ROOT / cfg["training"]["data_dir"]))
    initial = {}
    started = time.perf_counter()
    fresh = 0
    for index, job in enumerate(jobs, 1):
        name, seed, key = job["dataset"], job["seed"], job["id"]
        args = arguments(root, cfg, job)
        folder = directory(args, seed)
        unit = diagnostics[name]["unit_macs"]
        if not (root / "state" / ("train_" + key + ".json")).exists():
            fresh += 1
        trained = task(
            root,
            "train_" + key,
            "training",
            device,
            partial(fit, args, seed, partitions[name], unit, device),
            folder,
        )
        if (
            initial.setdefault((name, seed), trained["initial"]) != trained["initial"]
            or trained["split"] != partitions[name].digest
        ):
            raise ValueError("Mismatched paired initialization or partition")
        seen, roles = {}, {}
        for role in ("best", "final"):
            epoch = trained[role]
            path = folder / f"epoch{epoch:04d}.pt"
            state = torch.load(path, map_location="cpu")
            # Hash tensor contents, independent of optimizer state and epoch.
            digest = hashlib.sha256()
            for tensor in state["state_dict"].values():
                digest.update(tensor.numpy().tobytes())
            identity = digest.hexdigest()
            roles[role] = seen.setdefault(identity, epoch)
            if role == "final" and roles[role] == roles["best"]:
                continue

            score = partial(evaluate_checkpoint, path, device, test[name], args, cfg["eval_rho"], unit)

            task(root, f"eval_{key}_{epoch}", "evaluation", device, score, inputs=identity)
        require(root / "state" / ("roles_" + key + ".json"), roles)
        remaining = sum(
            not (root / "state" / ("train_" + j["id"] + ".json")).exists() for j in jobs[index:]
        )
        eta = (time.perf_counter() - started) * remaining / max(fresh, 1) / 3600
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
    if report and not (root / "configuration.json").exists():
        raise ValueError("Missing B run")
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
        for file in ("portfolio/b_level/README.md", "tests/test_b_level.py"):
            if (ROOT / file).exists():
                cfg["sources"][file] = sha256(ROOT / file)
        require(root / "configuration.json", cfg)
        for d in ("raw", "logs", "state", "checkpoints"):
            (root / d).mkdir(exist_ok=True)
        jobs = plan(options.seeds) if options.mode != "calibrate" else []
        require(root / "plan.json", jobs)
        if not (root / "git_head.txt").exists() or not (root / "environment_freeze.txt").exists():
            atomic_text(
                root / "git_head.txt",
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True),
            )
            atomic_text(
                root / "git_status.txt",
                subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            )
            atomic_text(
                root / "environment_freeze.txt",
                "".join(f"{k}=={v}\n" for k, v in sorted(observed["packages"].items())),
            )
        with (root / "commands.txt").open("a") as stream:
            print(shlex.join([sys.executable, *sys.argv]), file=stream)
        print(f"B {options.mode} at {root}, {len(jobs)} training jobs", flush=True)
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
            attempts = list((root / "state").glob("attempt*"))
            pipeline(root, cfg, jobs)
            if len(attempts) != len(list((root / "state").glob("attempt*"))):
                raise ValueError("Smoke resume repeated work")
        rebuild(root, cfg, jobs)
    require(root / "completed.json", dict(jobs=len(jobs), mode=options.mode))
