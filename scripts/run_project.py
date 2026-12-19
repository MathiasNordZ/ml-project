"""Check historical evidence, rebuild saved figures, or reproduce experiments."""
# OpenAI Codex implemented optional Git metadata for extracted copies and
# clarified which commands require the original historical experiment archive.

import argparse
import csv
from datetime import datetime, timezone
from importlib import metadata
import json
import platform
from pathlib import Path
import re
import shlex
import subprocess
import sys

from verify_snapshot import sha256


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/reproducibility"
SEEDS = {0, 1, 2, 3, 4}
SUMMARIES = {
    "epsilon": "summary_d84e9281f0b2b881",
    "step_size": "summary_33d5dc020f3c80b7",
    "rho": "summary_45c95eccdd954118",
    "restarts": "summary_5e7b4d35a246c4db",
}


def git_metadata():
    """Return HEAD and short status, avoiding an enclosing checkout after extraction."""
    unavailable = "unavailable\n"
    if not (ROOT / ".git").exists():
        return unavailable, unavailable

    def read(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            )
        except (OSError, subprocess.CalledProcessError):
            return unavailable

    return read("rev-parse", "HEAD"), read("status", "--short")


def check_environment():
    import torch
    runtime = {"python": platform.python_version(), "torch-runtime": str(torch.__version__),
               "cuda-build": str(torch.version.cuda), "cudnn": str(torch.backends.cudnn.version())}
    installed = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version
                 for d in metadata.distributions()}
    failures = []
    with (EVIDENCE / "environment.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = row["component"]
            actual = (installed.get(name.removeprefix("distribution:"))
                      if name.startswith("distribution:") else runtime.get(name))
            if actual != row["version"]:
                failures.append(f"{name}: expected {row['version']}, found {actual}")
    if failures:
        raise ValueError("Environment differs from the recorded snapshot:\n" + "\n".join(failures))
    print("Recorded Python, package versions and PyTorch build match.", flush=True)


def check_seeds():
    cohorts = {}
    with (EVIDENCE / "runs.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["family"] not in {*SUMMARIES, "architecture", "confidence", "gradients"}:
                continue
            key = tuple(row[field] for field in ("family", "dataset", "arch", "method"))
            cohorts.setdefault(key, set()).add(int(row["seed"]))
    if len(cohorts) != 28 or any(seeds != SEEDS for seeds in cohorts.values()):
        raise ValueError("Expected seeds 0–4 in all 28 recorded evaluation cohort families")
    print("Fixed seeds 0–4 are present in all recorded evaluation cohort families.", flush=True)


def new_output(path):
    output = path.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "reproductions"):
        raise ValueError("Outputs inside the repository must be under reproductions/")
    output.mkdir(parents=True, exist_ok=False)
    return output


def render_commands(output):
    figures = output / "figures"
    def module(name, *args):
        return [sys.executable, "-B", "-m", name, *map(str, args)]
    jobs = [
        (ROOT, module("portfolio.plot_report", "--results-dir", ROOT / "results",
                      "--output-dir", figures / "report_v2")),
        (ROOT, module("portfolio.plot_sensitivity", "--summary-dir",
                      ROOT / "results/sensitivity/epsilon" / SUMMARIES["epsilon"],
                      "--output-dir", figures / "sensitivity_details_v2")),
        (ROOT, module("portfolio.plot_architecture", "--run-dir",
                      ROOT / "results/architecture_smallcnn_corrected_v2",
                      "--output-dir", figures / "architecture_v2")),
        (ROOT, module("portfolio.advanced.plot_diagnosis", "--output-dir", figures / "diagnostics_v2")),
        (ROOT, module("portfolio.attack_analysis.report", "--plot-only", "--input",
                      ROOT / "results/c_level/confidence_report", "--output", figures / "uncertainty_achieved_v2")),
        (ROOT, module("portfolio.attack_analysis.plot_gradients", "--input",
                      ROOT / "results/c_level/gradient_report_v3", "--output", figures / "gradient_diagnosis_v3")),
    ]
    config = json.loads((ROOT / "figures/training_v2/svhn_pilots/config.json").read_text())
    # Resolve historical absolute source paths against this copy of the repository.
    runs = [ROOT / "results" / Path(path).as_posix().split("/results/", 1)[1] for path in config["runs"]]
    jobs.append((ROOT, module("portfolio.advanced.plot_training", "--runs", *runs,
                              "--output", figures / "training_v2/svhn_pilots")))
    for experiment in SUMMARIES:
        budgets = (0.25, 0.5, 0.75) if experiment in {"epsilon", "step_size"} else (0.25,)
        for budget in budgets:
            source = ROOT / "results/sensitivity" / experiment / SUMMARIES[experiment] / "per_seed.csv"
            # The old plotter has a relative output path. A fresh working directory
            # redirects its figures without modifying its code or existing files.
            jobs.append((output, [sys.executable, "-B", str(ROOT / "scripts/plot_sensitivity.py"),
                                  experiment, "--csv", str(source), "--budget", str(budget)]))
    jobs.append((ROOT, [sys.executable, "-B", str(ROOT / "scripts/compute_report.py"),
                        "--output", str(output / "compute")]))
    return jobs


def check_rendered_figures(output):
    with (EVIDENCE / "figures.tsv").open() as handle:
        expected = {Path(row["pdf"]) for row in csv.DictReader(handle, delimiter="\t")
                    if row["pdf"].startswith("figures/")}
    actual = {p.relative_to(output) for p in (output / "figures").rglob("*.pdf")}
    if actual != expected:
        raise ValueError(f"Figure coverage differs: missing={expected-actual}, extra={actual-expected}")
    if any(not (output / p.with_suffix(".png")).is_file() for p in expected):
        raise ValueError("A rendered PDF has no PNG pair")
    print(f"Rebuilt all {len(expected)} top-level report figure pairs.", flush=True)


def record_sources(output):
    paths = set(ROOT.glob("*.py"))
    paths.add(ROOT / "README.md")
    for directory in ("portfolio", "models", "spiking", "scripts", "tests", "docs/reproducibility"):
        paths.update(p for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".sh", ".md", ".tsv"})
    paths.update(ROOT / name for name in ("requirements.txt", "pyproject.toml", "uv.lock"))
    with (output / "source_hashes.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["path", "sha256"])
        writer.writerows((str(p.relative_to(ROOT)), sha256(p)) for p in sorted(paths))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use full --include-training for both studies, adversarial-training for "
               "training alone, or training-report on a working copy of the saved run. "
               "The historical check and report modes require the original archive and "
               "recorded environment. With no arguments the default is report.",
    )
    # OpenAI Codex added descriptive command names and retained the original aliases.
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode in ("adversarial-training", "training-report", "b", "b-report"):
        from run_adversarial_training import main as training_main
        return training_main(sys.argv[2:], report=mode in ("training-report", "b-report"))
    if mode == "full" and ("--include-training" in sys.argv or "--include-b" in sys.argv):
        from run_adversarial_training import combined
        return combined(sys.argv[2:])
    # Keep the historical modes and their checks independent of the new pipeline.
    if len(sys.argv) > 1 and sys.argv[1] == "full":
        from full_reproduction import main as full_main
        full_main(sys.argv[2:])
        return
    parser.add_argument("mode", nargs="?", choices=("check", "report", "full"), default="report")
    parser.add_argument("--output", type=Path, help="new destination; default: reproductions/report_<UTC time>")
    args = parser.parse_args()
    check_environment()
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/verify_snapshot.py")], check=True)
    check_seeds()
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/verify_statistics.py")], check=True)
    if args.mode == "check":
        print("Preservation/environment checks passed; historical reproducibility gaps remain documented.")
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = new_output(args.output or ROOT / "reproductions" / f"report_{stamp}")
    record_sources(output)
    head, status = git_metadata()
    (output / "run.md").write_text(
        f"# Saved-results reproduction\n\nStarted UTC: {stamp}\n\nSource commit: `{head.strip()}`\n\n"
        f"Working tree at start:\n\n```text\n{status}```\n\n"
        "Source hashes and exact render commands are saved beside this file.\n"
        "No training or attack generation is performed. See the root README for historical limitations.\n")
    jobs = render_commands(output)
    with (output / "commands.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["cwd", "command"])
        for index, (cwd, command) in enumerate(jobs, 1):
            writer.writerow([str(cwd), shlex.join(command)])
            handle.flush()
            log = output / f"step_{index:02d}.log"
            print(f"[{index}/{len(jobs)}] {shlex.join(command)}", flush=True)
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Step {index} failed; see {log}. Preserved partial output: {output}")
    check_rendered_figures(output)
    print(f"Report figures and recorded compute report: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
