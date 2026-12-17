"""Plan completeness, preservation, failure recovery and compute accounting."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from full_reproduction import build_plan, learning_rate, run_job, write_json, write_timings


class FullReproductionTests(unittest.TestCase):
    def config(self):
        return dict(data_dir="/datasets", device="cpu", workers=0,
                    runtime={"gpu_type": None})

    def test_full_plan_covers_report(self):
        jobs = build_plan(Path("/fresh"), self.config())
        training = [j for j in jobs if j["kind"] == "training"]
        self.assertEqual(len(training), 40)
        self.assertEqual(len({j["id"] for j in jobs}), len(jobs))
        for dataset in ("cifar10", "svhn"):
            for arch in ("resnet18", "smallcnn_flat"):
                for method in ("clean", "pgd"):
                    rows = [j for j in training if (j["dataset"], j["arch"], j["method"]) == (dataset, arch, method)]
                    self.assertEqual({j["seed"] for j in rows}, set(range(5)))
                    for job in rows:
                        self.assertIn("--resume", job["command"])
                        self.assertNotIn("--reuse-from", job["command"])
                        self.assertTrue(any(str(arg).endswith("scripts/train_guard.py") for arg in job["command"]))
                        self.assertEqual(job["command"][job["command"].index("--profile") + 1], "full")
        for sweep in ("epsilon", "step_size", "rho", "restarts"):
            self.assertEqual(sum(j.get("sweep") == sweep for j in jobs), 20)
        for analysis in ("confidence", "gradients"):
            self.assertEqual(sum(j.get("analysis") == analysis for j in jobs), 20)
        self.assertEqual(sum(j["kind"] == "pilot" for j in jobs), 13)
        for job in jobs:
            for arg in job["command"]:
                self.assertFalse(str(arg).startswith(str(Path(__file__).resolve().parents[1] / "results")))

    def test_explicit_learning_rates_and_suffix(self):
        self.assertEqual(learning_rate("svhn", "resnet18", "pgd"), .03)
        self.assertEqual(learning_rate("cifar10", "smallcnn_flat", "pgd"), .01)
        jobs = build_plan(Path("/fresh"), self.config(), smoke=True)
        self.assertEqual(sum(j["kind"] == "training" for j in jobs), 8)
        self.assertEqual(sum(j["kind"] == "benchmark" for j in jobs), 8)
        svhn_pgd = next(j for j in jobs if j["id"] == "smoke/svhn_resnet18_pgd_seed0_lr003")
        self.assertTrue(str(svhn_pgd["command"][-1]).endswith("seed0_lr003.pt"))

    def report_job(self, output, code):
        return dict(id="smoke/report", kind="report", published=str(output / "published"),
                    command=[sys.executable, "-c", code, "{output}"])

    def test_completed_task_skips_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            job = self.report_job(output, "import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.mkdir(parents=True); (p/'value').write_text('original')")
            run_job(output, job, self.config())
            artifact = output / "published/value"
            before = artifact.stat().st_mtime_ns
            run_job(output, job, self.config())
            self.assertEqual(artifact.stat().st_mtime_ns, before)
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Completed artifact changed"):
                run_job(output, job, self.config())

    def test_failed_report_preserved_and_retry_uses_new_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            code = ("import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.mkdir(parents=True); "
                    "(p/'value').write_text('partial'); sys.exit(1 if p.name.endswith('001') else 0)")
            job = self.report_job(output, code)
            with self.assertRaises(RuntimeError):
                run_job(output, job, self.config())
            first = output / "staging/smoke__report_001/value"
            self.assertEqual(first.read_text(), "partial")
            run_job(output, job, self.config())
            self.assertEqual(first.read_text(), "partial")
            self.assertTrue((output / "published/value").is_file())
            state = json.loads((output / "state/smoke__report.json").read_text())
            self.assertEqual(len(state["attempts"]), 2)

    def test_unowned_destination_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "published").mkdir()
            (output / "published/valuable").write_text("preserve")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                run_job(output, self.report_job(output, "raise AssertionError()"), self.config())
            self.assertEqual((output / "published/valuable").read_text(), "preserve")

    def test_unknown_time_is_exposed_and_cpu_reports_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for name, kind, seconds in (("train", "training", 3600), ("plot", "report", 500), ("lost", "evaluation", None)):
                write_json(output / "state" / (name + ".json"), dict(kind=kind, attempts=[
                    dict(status="interrupted", started_utc="now", elapsed_seconds=seconds)]))
            config = dict(device="cuda:0", runtime={"gpu_type": "Test GPU"})
            write_timings(output, config)
            totals = json.loads((output / "compute_totals.json").read_text())
            self.assertEqual(totals["total_recorded_gpu_hours"], 1.)
            self.assertEqual(totals["unknown_duration_attempts"], 1)

    def test_compute_report_uses_five_seeds_and_sample_sd(self):
        import math
        import pandas as pd
        import torch
        from full_reproduction_report import compute_report
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output / "experiment/checkpoints"
            folder.mkdir(parents=True)
            from itertools import product
            for dataset, arch, method, seed in product(("cifar10", "svhn"),
                    ("resnet18", "smallcnn_flat"), ("clean", "pgd"), range(5)):
                torch.save(dict(dataset=dataset, arch=arch, method=method, seed=seed,
                    train_seconds=seed+1, train_gpu_hours=(seed+1)/3600),
                    folder / f"{dataset}_{arch}_{method}_{seed}.pt")
            write_json(output / "compute_totals.json", dict(total_recorded_gpu_hours=1,
                unknown_duration_attempts=0, training_wall_seconds=3600, evaluation_wall_seconds=0))
            compute_report(output, self.config())
            table = pd.read_csv(output / "training_compute_aggregate.csv")
            self.assertEqual(len(table), 8)
            self.assertTrue(table.seed_count.eq(5).all())
            self.assertTrue(table.train_seconds_mean.eq(3).all())
            self.assertAlmostEqual(table.train_seconds_sd.iloc[0], math.sqrt(2.5))

    def test_estimate_counts_shared_budgets_and_restart_prefixes_once(self):
        import pandas as pd
        from full_reproduction_report import unique_attack_seconds
        rows = []
        for attack, rho, multiplier in (("full_pgd", float("nan"), 1),
                ("spiking_pgd", .01, 2), ("early_stopped_pgd", .01, 1)):
            for restarts in (1, 3, 5):
                row = dict(attack=attack, batch=0, rho=rho,
                           restarts=restarts, seconds=restarts * multiplier)
                rows.append(row)
                if attack == "spiking_pgd":
                    rows.append(dict(row))
        self.assertEqual(unique_attack_seconds(pd.DataFrame(rows)), 20)


if __name__ == "__main__":
    unittest.main()
