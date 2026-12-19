"""Fresh experimental reproduction, using the existing trainers and evaluators.

No historical checkpoint or result is reused. Run through run_project.py full.
"""
# OpenAI Codex helped document task recovery and made Git metadata optional.
# The portfolio still records source hashes to detect changes when resuming.

import argparse
from datetime import datetime, timezone
import fcntl
from importlib import metadata
from itertools import product
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import time

from verify_snapshot import sha256

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cifar10", "svhn")
ARCHES = ("resnet18", "smallcnn_flat")
METHODS = ("clean", "pgd")
SEEDS = list(range(5))
SWEEPS = ("epsilon", "step_size", "rho", "restarts")
RHO = "0,0.0001,0.00025,0.0005,0.001,0.0015,0.002,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01,0.012,0.014,0.016,0.018,0.02,0.025,0.03"
SMALL_RHO = RHO + ",0.04,0.06,0.08,0.12,0.2,0.5,1"
TRAIN_SIZE = {"cifar10": 50000, "svhn": 73257}
TEST_SIZE = {"cifar10": 10000, "svhn": 26032}


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def learning_rate(dataset, arch, method):
    if arch == "smallcnn_flat":
        return .1 if (dataset, method) == ("cifar10", "clean") else .01
    return .03 if (dataset, method) == ("svhn", "pgd") else .1


def checkpoint_name(dataset, arch, method, seed):
    suffix = "_lr003" if (dataset, arch, method) == ("svhn", "resnet18", "pgd") else ""
    return f"{dataset}_{arch}_{method}_seed{seed}{suffix}.pt"


def module(name, *args):
    return [sys.executable, "-u", "-B", "-m", name, *map(str, args)]


def helper(action, *args):
    return [sys.executable, "-u", "-B", str(ROOT / "scripts/full_reproduction_report.py"),
            action, *map(str, args)]


def build_plan(output, config, smoke=False):
    """Explicit commands are also the machine-readable experimental protocol."""
    directory = output / "smoke" if smoke else output / "experiment"
    checkpoints = directory / "checkpoints"
    raw = directory / "raw"
    results = directory / "results"
    seeds = [0] if smoke else SEEDS
    jobs = []

    def add(name, kind, command, published=None, **info):
        jobs.append(dict(id=("smoke/" if smoke else "full/") + name, kind=kind,
                         command=command, published=str(published) if published else None, **info))

    common = ["--data-dir", config["data_dir"], "--device", config["device"],
              "--workers", config["workers"]]
    for dataset, arch, method, seed in product(DATASETS, ARCHES, METHODS, seeds):
        checkpoint = checkpoints / checkpoint_name(dataset, arch, method, seed)
        training = module("portfolio.train", *common,
            "--dataset", dataset, "--arch", arch, "--method", method, "--seed", seed,
            "--epochs", 1 if smoke else 20, "--batch-size", 128,
            "--lr", learning_rate(dataset, arch, method), "--attack-steps", 10,
            "--epsilon", 8/255, "--step-size", 2/255, "--rho", .02,
            "--max-train-batches", 2 if smoke else 0,
            "--max-eval-batches", 1 if smoke else 0, "--resume", "--output", checkpoint)
        guarded = [sys.executable, "-u", "-B", str(ROOT / "scripts/train_guard.py"),
                   "--checkpoint", str(checkpoint), "--profile", "smoke" if smoke else "full", "--", *training]
        add(checkpoint.stem, "training", guarded,
            dataset=dataset, arch=arch, method=method, seed=seed)

    for sweep, dataset, method, seed in product(SWEEPS, DATASETS, METHODS, seeds):
        add(f"{sweep}/{dataset}_{method}_{seed}", "evaluation", module("portfolio.sensitivity",
            sweep, *common, "--datasets", dataset, "--methods", method, "--seeds", seed,
            "--checkpoint-dir", checkpoints, "--output-dir", raw / "sensitivity",
            "--batch-size", 64, "--max-batches", 1 if smoke else 0,
            "--calibration-batches", 1 if smoke else 4,
            "--rho-candidates", RHO, "--budgets", "0.25,0.5,0.75"),
            dataset=dataset, method=method, seed=seed, sweep=sweep)

    add("architecture", "evaluation", module("portfolio.architecture", "--run-dir",
        raw / "architecture", "evaluate", *common, "--checkpoints", checkpoints,
        "--reference-checkpoints", checkpoints, "--reference-batches",
        raw / "sensitivity/epsilon/batches", "--datasets", *DATASETS,
        "--methods", *METHODS, "--seeds", *seeds, "--batch-size", 64,
        "--calibration-batches", 1 if smoke else 4,
        "--max-batches", 1 if smoke else 0, "--rho-candidates", SMALL_RHO))

    for analysis, dataset, method, seed in product(("confidence", "gradients"), DATASETS, METHODS, seeds):
        command = module("portfolio.attack_analysis.run", analysis, *common,
            "--datasets", dataset, "--regimes", method, "--seeds", seed,
            "--checkpoint-dir", checkpoints, "--calibration-dir", raw / "sensitivity/epsilon/batches",
            "--samples", 64 if smoke else (0 if analysis == "confidence" else 1000),
            "--subset-seed", 2208, "--batch-size", 64, "--warmup", 1,
            "--budgets", .25, .5, .75, "--rhos", 0, .001, .005, .01, .02, .03,
            "--svhn-pgd-suffix", "_lr003", "--output", raw / "attack_analysis")
        # Keep 20 steps in the pilot so the gradient estimate uses real full-step costs.
        add(f"{analysis}/{dataset}_{method}_{seed}", "evaluation", command,
            dataset=dataset, method=method, seed=seed, analysis=analysis)

    # Reproduce the report's LR diagnosis and six SVHN held-out training histories.
    # These remain labelled pilots; their test split never selects a learning rate.
    for dataset in DATASETS:
        add(f"attack_audit/{dataset}", "evaluation", helper("audit", "--input", dataset,
            "--output", "{output}", "--data-dir", config["data_dir"],
            "--device", config["device"]), raw / "attack_audits" / dataset)
    for dataset, lr in product(DATASETS, (.1, .03, .01, .003)):
        pilot = raw / "diagnostics" / dataset / f"lr_{str(lr).replace('.', 'p')}"
        add(f"lr/{dataset}/{lr}", "pilot", module("portfolio.advanced.train", *common,
            "--dataset", dataset, "--arch", "smallcnn_flat", "--method", "pgd",
            "--seeds", 0, "--epochs", 20, "--stop-after-epochs", 5,
            "--record-diagnostics", "--attack-steps", 10, "--epsilon", 8/255,
            "--step-size", 2/255, "--lr", lr, "--rho", .02, "--rho-schedule", "constant",
            "--batch-size", 128, "--validation-fraction", .1, "--split-seed", 2026,
            "--validation-seed", 17000, "--validation-steps", 20,
            "--validation-restarts", 1, "--patience", 0, "--min-delta", 0,
            "--max-train-batches", 1 if smoke else 0,
            "--max-val-batches", 1 if smoke else 0, "--output", pilot), dataset=dataset)
    for seed in seeds:
        add(f"training_history/{seed}", "pilot", module("portfolio.advanced.train", *common,
            "--dataset", "svhn", "--arch", "smallcnn_flat", "--method", "clean",
            "--seeds", seed, "--epochs", 20, "--stop-after-epochs", 5,
            "--attack-steps", 10, "--epsilon", 8/255, "--step-size", 2/255,
            "--lr", .01, "--rho", .02, "--rho-schedule", "constant", "--batch-size", 128,
            "--validation-fraction", .1, "--split-seed", 2026, "--validation-seed", 17000,
            "--validation-steps", 20, "--validation-restarts", 1, "--patience", 0,
            "--min-delta", 0, "--max-train-batches", 1 if smoke else 0,
            "--max-val-batches", 1 if smoke else 0, "--output", raw / "training_history"),
            dataset="svhn")

    if smoke:
        # Amortize worker/kernel startup before extrapolating to thousands of batches.
        for dataset, arch, method in product(DATASETS, ARCHES, METHODS):
            add(f"benchmark/{dataset}/{arch}/{method}", "benchmark", helper("benchmark",
                "--input", dataset, "--arch", arch, "--method", method,
                "--lr", learning_rate(dataset, arch, method), *common,
                "--output", "{output}"), directory / "benchmarks" / f"{dataset}_{arch}_{method}")

    for sweep in SWEEPS:
        add(f"summarize/{sweep}", "report", helper("sensitivity", "--input",
            raw / "sensitivity" / sweep / "batches", "--output", "{output}",
            "--smoke" if smoke else "--full"), results / "sensitivity" / sweep / "summary_full")
    add("main_tables", "report", helper("main", "--input", raw / "sensitivity/epsilon/batches",
        "--output", "{output}", "--smoke" if smoke else "--full"), results / "main")
    add("architecture_report", "report", helper("architecture", "--input", raw / "architecture",
        "--output", "{output}"), results / "architecture")
    for analysis in ("confidence", "gradients"):
        add(f"{analysis}_report", "report", module("portfolio.attack_analysis.report", "--input",
            raw / "attack_analysis" / analysis, "--output", "{output}"), results / analysis)
    add("gradient_figures", "report", module("portfolio.attack_analysis.plot_gradients", "--input",
        results / "gradients", "--output", "{output}"), directory / "figures/gradient_diagnosis")
    add("confidence_figures", "report", module("portfolio.attack_analysis.report", "--plot-only",
        "--input", results / "confidence", "--output", "{output}"), directory / "figures/uncertainty")
    add("pilot_reports", "report", helper("pilots", "--input", raw,
        "--output", "{output}", "--smoke" if smoke else "--full"), directory / "figures/pilots")
    # Five-seed figure loaders deliberately reject a one-seed smoke cohort.
    if not smoke:
        add("report_figures", "report", helper("figures", "--input", results,
            "--output", "{output}"), directory / "figures/report")
    return jobs


def source_inventory():
    paths = [ROOT / "requirements.txt", ROOT / "requirements-full.in", ROOT / "pyproject.toml", ROOT / "uv.lock"]
    paths += list(ROOT.glob("*.py"))
    for folder in ("scripts", "portfolio", "models", "spiking"):
        paths += list((ROOT / folder).rglob("*.py"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(set(paths))}


def runtime(device):
    import torch
    from portfolio.common import get_device
    selected = get_device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("Use CPU or CUDA for the existing measured-time evaluators")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; --device cpu supports a CPU smoke test")
    if selected.type == "cuda":
        selected = torch.device("cuda", selected.index or 0)
    return dict(device=str(selected), gpu_type=torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
        python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        packages={d.metadata["Name"]: d.version for d in metadata.distributions()})


def input_inventory(data_dir):
    # Hash data once before experiments; exclude download archives and unrelated data.
    paths = list(data_dir.glob("cifar-10-batches-py/*")) + list(data_dir.glob("*32x32.mat"))
    return {str(p.resolve()): sha256(p) for p in sorted(paths) if p.is_file()}


def artifact_inventory(directory):
    return {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob("*"))
            if p.is_file()}


def job_artifacts(output, job, command, destination):
    if destination:
        return [p for p in destination.rglob("*") if p.is_file()]
    if job["kind"] == "training":
        checkpoint = Path(command[command.index("--output") + 1])
        return [checkpoint, checkpoint.with_suffix(".health.json"),
                checkpoint.with_suffix(".training_history.json"), checkpoint.with_suffix(".training_history.csv")]
    directory = output / ("smoke" if job["id"].startswith("smoke/") else "experiment") / "raw"
    if "sweep" in job:
        pattern = f"{job['dataset']}_resnet18_{job['method']}_seed{job['seed']}_eps*"
        return list((directory / "sensitivity" / job["sweep"] / "batches").glob(pattern))
    if "analysis" in job:
        folder = directory / "attack_analysis" / job["analysis"] / f"{job['dataset']}_resnet18_{job['method']}_seed{job['seed']}"
        return [p for p in folder.rglob("*") if p.is_file()]
    if job["id"].endswith("/architecture"):
        return [p for p in (directory / "architecture").rglob("*") if p.is_file()]
    if job["kind"] == "pilot":
        folder = Path(command[command.index("--output") + 1])
        # Each training-history task owns a single seed, despite sharing --output.
        if "/training_history/" in job["id"]:
            folder /= f"svhn_smallcnn_flat_clean_constant_seed{job['id'].split('/')[-1]}"
        return [p for p in folder.rglob("*") if p.is_file()]
    raise ValueError(f"Unspecified artifacts for {job['id']}")


def run_job(output, job, config):
    """Run one planned command or verify the hashes of its completed outputs.

    Keep attempts under output/state so a retry can distinguish an interrupted
    process from a published report whose final state update was interrupted.
    """
    state_path = output / "state" / (job["id"].replace("/", "__") + ".json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"attempts": []}
    if state.get("status") == "completed":
        # Detect deleted/corrupted completed artifacts rather than silently skipping.
        for name, digest in state["artifacts"].items():
            path = output / name
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f"Completed artifact changed: {path}; preserve this run and use a fresh output")
        print(f"Completed: {job['id']}", flush=True)
        return
    if state.get("status") == "running":
        pid = state["attempts"][-1].get("child_pid")
        if pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError(f"Previous task process {pid} is still alive; leave it running before resuming")
        state["attempts"][-1].update(status="interrupted", finished_utc=utc())
        # Abrupt host/process termination has no reliable end time. Expose this gap.
        state["attempts"][-1]["elapsed_seconds"] = None
    attempt = dict(started_utc=utc(), status="running", elapsed_seconds=None)
    state["attempts"].append(attempt)
    state.update(status="running", kind=job["kind"], command=job["command"])
    attempt_number = len(state["attempts"])
    log = output / "logs" / f"{job['id'].replace('/', '__')}_{attempt_number:03d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    destination = Path(job["published"]) if job["published"] else None
    staging = output / "staging" / f"{job['id'].replace('/', '__')}_{attempt_number:03d}"
    command = [str(staging) if arg == "{output}" else str(arg) for arg in job["command"]]
    attempt.update(command=command, log=str(log.relative_to(output)))
    write_json(state_path, state)
    print(f"Running: {job['id']} (log: {log})", flush=True)
    started = time.perf_counter()
    process = None
    try:
        # A fresh staging directory makes reports resumable without overwriting partial reports.
        if destination and destination.exists():
            # Recovery if publication succeeded immediately before an interruption.
            marker = destination / ".reproduction_complete.json"
            if not marker.is_file() or json.loads(marker.read_text()) != job:
                raise ValueError(f"Refusing to overwrite {destination}")
        else:
            environment = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
            with log.open("x") as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                attempt["child_pid"] = process.pid
                write_json(state_path, state)
                code = process.wait()
            if code:
                raise RuntimeError(f"{job['id']} exited {code}; see {log}")
            if destination:
                write_json(staging / ".reproduction_complete.json", job)
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(destination)
        state["status"] = attempt["status"] = "completed"
    except BaseException:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
        state["status"] = attempt["status"] = "interrupted"
        raise
    finally:
        attempt.update(finished_utc=utc(), elapsed_seconds=time.perf_counter() - started)
        if state["status"] == "completed":
            files = job_artifacts(output, job, command, destination)
            if not files:
                raise ValueError(f"No output artifacts found for {job['id']}")
            state["artifacts"] = {str(p.relative_to(output)): sha256(p) for p in files}
        write_json(state_path, state)
        write_timings(output, config)


def write_timings(output, config):
    import csv
    rows = []
    for path in sorted((output / "state").glob("*.json")):
        state = json.loads(path.read_text())
        for index, attempt in enumerate(state["attempts"], 1):
            seconds = attempt["elapsed_seconds"]
            gpu = config["device"].startswith("cuda") and state["kind"] != "report"
            rows.append(dict(task=path.stem, kind=state["kind"], attempt=index,
                status=attempt["status"], started_utc=attempt["started_utc"],
                elapsed_seconds=seconds, gpu_type=config["runtime"]["gpu_type"],
                allocated_gpu_hours=seconds / 3600 if gpu and seconds is not None else (None if gpu else 0)))
    if rows:
        with (output / "timings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "compute_totals.json", dict(
        training_wall_seconds=sum(r["elapsed_seconds"] or 0 for r in rows if r["kind"] in {"training", "pilot", "benchmark"}),
        evaluation_wall_seconds=sum(r["elapsed_seconds"] or 0 for r in rows if r["kind"] == "evaluation"),
        total_recorded_gpu_hours=sum(r["allocated_gpu_hours"] or 0 for r in rows),
        unknown_duration_attempts=sum(r["elapsed_seconds"] is None for r in rows),
        definition="Single-GPU allocated wall hours, including loading/calibration/serialization and failed attempts; "
                   "CPU-only reporting excluded. Unknown interruption durations excluded, never treated as measured zero."))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With run_project.py full --include-training, use --training-output, "
               "--training-rho and --evaluation-rho for the adversarial training study.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="run real-data smoke and write compute estimate, then stop")
    parser.add_argument("--plan-only", action="store_true", help="record commands without downloading data or running experiments")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)
    def terminate(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}; saving this run's progress")
    signal.signal(signal.SIGTERM, terminate)
    if args.workers < 0 or (args.resume and args.output is None):
        parser.error("workers must be nonnegative; --resume requires --output")
    # Lazy import permits use from scripts/ and python -m scripts.run_project alike.
    sys.path.insert(0, str(ROOT))
    from run_project import git_metadata, new_output, record_sources
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    requested = args.output or ROOT / "reproductions" / f"full_{stamp}"
    if args.resume:
        output = requested.resolve(strict=True)
        # Apply the same historical-directory protection on resume.
        if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "reproductions"):
            raise ValueError("Resume output must be under reproductions/ or outside the repository")
    else:
        output = new_output(requested)
    # Prevent simultaneous invocations from racing on the same run directory.
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another reproduction owns {output}") from error
        observed = runtime(args.device)
        from train_guard import POLICY
        config = dict(protocol_version=2, data_dir=str(args.data_dir.resolve()),
                      device=observed["device"], workers=args.workers, seeds=SEEDS,
                      runtime=observed, training_health_policy=POLICY, sources=source_inventory())
        config_path = output / "configuration.json"
        if args.resume:
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Source, environment or configuration changed; use a new output directory")
        else:
            write_json(config_path, config)
            (output / "environment_freeze.txt").write_text("\n".join(
                f"{name}=={version}" for name, version in sorted(observed["packages"].items())) + "\n")
            record_sources(output)
            head, status = git_metadata()
            (output / "git_status.txt").write_text(status)
            (output / "git_head.txt").write_text(head)
        smoke = build_plan(output, config, smoke=True)
        full = build_plan(output, config)
        write_json(output / "plan.json", dict(smoke=smoke, full=full))
        (output / "commands.txt").write_text("\n".join(
            f"# {j['id']}\n{shlex.join(map(str, j['command']))}" for j in smoke + full) + "\n")
        if args.plan_only:
            print(f"Plan only: {output}; {len(full)} full tasks plus {len(smoke)} preflight tasks")
            return
        # Download only missing datasets through the existing torchvision loaders.
        from portfolio.common import make_dataset
        for dataset, train in product(DATASETS, (True, False)):
            make_dataset(dataset, config["data_dir"], train=train)
        inputs = input_inventory(args.data_dir)
        input_path = output / "data_hashes.json"
        if input_path.exists() and json.loads(input_path.read_text()) != inputs:
            raise ValueError("Dataset bytes changed since this run started")
        write_json(input_path, inputs)
        for job in smoke:
            run_job(output, job, config)
        from full_reproduction_report import estimate
        estimate(output, config)
        if args.smoke_only:
            print(f"Smoke passed. Measured estimate: {output / 'estimate.md'}", flush=True)
            return
        for job in full:
            run_job(output, job, config)
        from full_reproduction_report import compute_report
        compute_report(output, config)
        # Final hashes include all new checkpoints, raw results, statistics and figures.
        write_json(output / "experiment_hashes.json", artifact_inventory(output / "experiment"))
        write_json(output / "completed.json", dict(finished_utc=utc(), full_tasks=len(full)))
        print(f"Full experimental reproduction completed: {output}", flush=True)


if __name__ == "__main__":
    main()
