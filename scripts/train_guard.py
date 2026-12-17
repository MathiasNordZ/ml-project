"""Monitor the existing trainer without changing its optimization or evaluators."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from full_reproduction import write_json
from verify_snapshot import sha256

POLICY = dict(version=1, grace_epochs=10, window=5, accuracy_margin=.02,
              min_loss_improvement=.01, min_accuracy_improvement=.01)
EPOCH = re.compile(r"epoch=(\d+)/(\d+) loss=(\S+) train_acc=(\S+) test_acc=(\S+) epoch_seconds=(\S+)")


def parse_epoch(line):
    match = EPOCH.search(line)
    if match is None:
        return None
    epoch, total, loss, train, test, seconds = match.groups()
    return dict(epoch=int(epoch), total_epochs=int(total), loss=float(loss),
                train_accuracy=float(train), test_accuracy=float(test), seconds=float(seconds))


def assess(history, baseline, policy=POLICY):
    """Only training metrics affect decisions. Test accuracy is logged, never tuned on."""
    latest = history[-1]
    if not all(math.isfinite(latest[key]) for key in ("loss", "train_accuracy")):
        return "failed", "Nonfinite training loss or accuracy"
    if latest["epoch"] < policy["grace_epochs"] or len(history) < policy["window"]:
        return "continue", None
    window = history[-policy["window"]:]
    if [r["epoch"] for r in window] != list(range(latest["epoch"] - len(window) + 1, latest["epoch"] + 1)):
        return "continue", None
    loss_gain = (window[0]["loss"] - min(r["loss"] for r in window)) / max(abs(window[0]["loss"]), 1e-12)
    accuracy_gain = max(r["train_accuracy"] for r in window) - window[0]["train_accuracy"]
    plateau = (loss_gain <= policy["min_loss_improvement"]
               and accuracy_gain <= policy["min_accuracy_improvement"])
    if not plateau:
        return "continue", None
    if max(r["train_accuracy"] for r in window) <= baseline + policy["accuracy_margin"]:
        return "failed", "Persistent training plateau near the majority-class baseline"
    return "warning", "Training plateau with accuracy above the failure threshold; fixed schedule continues"


def training_probe(dataset, data_dir):
    """A fixed balanced training probe avoids selecting models on test accuracy."""
    import torch
    from portfolio.common import make_dataset
    data = make_dataset(dataset, data_dir, train=True)
    labels = torch.as_tensor(data.targets if dataset == "cifar10" else data.labels)
    baseline = float(torch.bincount(labels, minlength=10).max() / len(labels))
    indices = [int(index) for label in range(10)
               for index in torch.where(labels == label)[0][:16]]
    images, targets = zip(*(data[index] for index in indices))
    return baseline, torch.stack(images), torch.tensor(targets)


def final_check(checkpoint, x, y, smoke):
    import torch
    from portfolio.common import load_checkpoint_model
    from portfolio.check_training import check_model
    model, state = load_checkpoint_model(str(checkpoint), torch.device("cpu"))
    if any(not value.isfinite().all() for value in model.state_dict().values()):
        raise ValueError("Checkpoint contains nonfinite weights or buffers")
    if smoke:
        with torch.no_grad():
            if not model(x).isfinite().all():
                raise ValueError("Smoke checkpoint contains nonfinite logits")
        return dict(numerical_check_passed=True, expected_epochs=state["epochs"],
                    convergence_check="skipped for capped smoke training")
    config = state.get("training_config", {})
    if config.get("max_train_batches") or config.get("epochs", 0) < POLICY["grace_epochs"]:
        raise ValueError("Full health checks require uncapped training and the complete grace period")
    return dict(check_model(model, x, y), expected_epochs=state["epochs"])


def stop_child(process):
    if process is not None and process.poll() is None:
        # This process group was created here and contains only this training job.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_guarded(command, checkpoint, smoke=False):
    import torch
    torch.set_num_threads(1)
    if "--resume" not in command or Path(command[command.index("--output") + 1]).resolve() != checkpoint.resolve():
        raise ValueError("Guard requires resumable training with the specified checkpoint")
    dataset = command[command.index("--dataset") + 1]
    data_dir = command[command.index("--data-dir") + 1]
    history_path = checkpoint.with_suffix(".training_history.json")
    report_path = checkpoint.with_suffix(".health.json")
    spec = dict(command=command, policy=POLICY, smoke=smoke)
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["spec"] != spec:
            raise ValueError("Health policy or training command changed; use a fresh output")
        if report["status"] == "failed":
            raise ValueError(f"Training was flagged previously: {report['reason']}. See {report_path}")
        if not checkpoint.is_file() or sha256(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after its training health check")
        print(f"Completed training and health check: {checkpoint}", flush=True)
        return
    baseline, x, y = training_probe(dataset, data_dir)
    history, warnings = [], []
    if history_path.exists():
        saved = json.loads(history_path.read_text())
        if saved["spec"] != spec or saved["majority_baseline"] != baseline:
            raise ValueError("Training history provenance differs; use a fresh output")
        history, warnings = saved["epochs"], saved["warnings"]
        if pid := saved.get("active_child_pid"):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError(f"Earlier trainer {pid} is still running; leave it running before resuming")
    process = None
    try:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", start_new_session=True)
        write_json(history_path, dict(spec=spec, majority_baseline=baseline, epochs=history,
                                     warnings=warnings, active_child_pid=process.pid))
        for line in process.stdout:
            print(line, end="", flush=True)
            row = parse_epoch(line)
            if row is None:
                continue
            # A resumed unfinished epoch replaces its earlier log row, never counts twice.
            history = [r for r in history if r["epoch"] < row["epoch"]] + [row]
            warnings = [r for r in warnings if r["epoch"] < row["epoch"]]
            status, reason = assess(history, baseline) if not smoke else (
                ("continue", None) if all(math.isfinite(row[k]) for k in ("loss", "train_accuracy"))
                else ("failed", "Nonfinite smoke training metrics"))
            if status == "warning":
                warnings.append(dict(epoch=row["epoch"], reason=reason))
                print(f"Training health warning: {reason}", flush=True)
            write_json(history_path, dict(spec=spec, majority_baseline=baseline, epochs=history,
                                         warnings=warnings, active_child_pid=process.pid))
            if status == "failed":
                raise ValueError(reason)
        if process.wait():
            raise RuntimeError(f"Trainer exited with code {process.returncode}")
        metrics = final_check(checkpoint, x, y, smoke)
        if [r["epoch"] for r in history] != list(range(1, metrics["expected_epochs"] + 1)):
            raise ValueError("Missing epoch history; training health cannot be verified")
        # Recoverable history is JSON; CSV is convenient for plotting after successful training.
        temporary = checkpoint.with_suffix(".training_history.csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        temporary.replace(checkpoint.with_suffix(".training_history.csv"))
        write_json(report_path, dict(spec=spec, status="passed", checkpoint_sha256=sha256(checkpoint),
            majority_baseline=baseline, warnings=warnings, probe_examples=len(y), **metrics))
        print(f"Training health check passed: {report_path}", flush=True)
    except (ValueError, RuntimeError) as error:
        write_json(report_path, dict(spec=spec, status="failed", reason=str(error),
            majority_baseline=baseline, checkpoint_preserved=checkpoint.exists(),
            progress_preserved=checkpoint.with_suffix(checkpoint.suffix + ".resume").exists(), warnings=warnings))
        raise
    finally:
        stop_child(process)
        if process is not None:
            if process.stdout is not None:
                # Preserve epoch lines already buffered when an interruption arrived.
                for line in process.stdout:
                    print(line, end="", flush=True)
                    row = parse_epoch(line)
                    if row is not None and (not history or row["epoch"] > history[-1]["epoch"]):
                        history.append(row)
                process.stdout.close()
            write_json(history_path, dict(spec=spec, majority_baseline=baseline, epochs=history,
                                         warnings=warnings, active_child_pid=process.pid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    def terminate(signum, frame):
        raise KeyboardInterrupt("Stopping this training job; completed epoch checkpoints are preserved")
    signal.signal(signal.SIGTERM, terminate)
    try:
        run_guarded(command, args.checkpoint, smoke=args.profile == "smoke")
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"Training health failure: {error}. No automatic parameter changes or retries.")


if __name__ == "__main__":
    main()
