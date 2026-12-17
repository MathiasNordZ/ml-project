"""Normal plateaus continue; failed learning stops without discarding evidence."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_guard import POLICY, assess, parse_epoch, run_guarded


def history(accuracy=.8, loss=.5):
    return [dict(epoch=epoch, loss=loss, train_accuracy=accuracy, test_accuracy=.01)
            for epoch in range(1, 11)]


class TrainingGuardTests(unittest.TestCase):
    def test_epoch_parser_accepts_native_output_and_nonfinite_values(self):
        row = parse_epoch("epoch=10/20 loss=nan train_acc=0.1000 test_acc=0.1000 epoch_seconds=0.2\n")
        self.assertEqual(row["epoch"], 10)
        self.assertEqual(assess([row], .1)[0], "failed")
        self.assertIsNone(parse_epoch("Saved checkpoint: example.pt"))

    def test_healthy_plateau_warns_and_continues(self):
        self.assertEqual(assess(history(), .1)[0], "warning")

    def test_low_plateau_fails_after_grace_period(self):
        rows = history(.11, 2.3)
        self.assertEqual(assess(rows[:9], .1)[0], "continue")
        self.assertEqual(assess(rows, .1)[0], "failed")
        # SVHN uses the actual training majority baseline, not a uniform 10%.
        self.assertEqual(assess(history(.2, 2.3), .19)[0], "failed")

    def test_low_but_improving_training_is_not_rejected(self):
        rows = history(.11, 2.3)
        for row in rows:
            row["loss"] -= row["epoch"] * .03
        self.assertEqual(assess(rows, .1)[0], "continue")

    def test_test_accuracy_does_not_control_decisions(self):
        rows = history()
        low = assess(rows, .1)
        for row in rows:
            row["test_accuracy"] = 1.
        self.assertEqual(assess(rows, .1), low)

    def command(self, checkpoint, accuracy):
        script = """
from pathlib import Path
import sys,time
p=Path(sys.argv[sys.argv.index('--output')+1])
progress=p.with_suffix(p.suffix+'.resume')
start=int(progress.read_text()) if progress.exists() else 0
for epoch in range(start+1,21):
    progress.write_text(str(epoch))
    print(f'epoch={epoch}/20 loss=0.5000 train_acc=ACCURACY test_acc=0.0100 epoch_seconds=0.1',flush=True)
    time.sleep(.01)
p.write_bytes(b'completed training')
progress.unlink()
""".replace("ACCURACY", str(accuracy))
        return [sys.executable, "-u", "-c", script, "--dataset", "cifar10",
                "--data-dir", "/unused", "--output", str(checkpoint), "--resume"]

    def mocks(self):
        import torch
        return patch("train_guard.training_probe", return_value=(.1, torch.zeros(2, 3, 2, 2), torch.tensor([0, 1])))

    def test_failed_training_stops_early_preserves_progress_and_blocks_retry(self):
        with tempfile.TemporaryDirectory() as directory, self.mocks():
            checkpoint = Path(directory) / "failed.pt"
            command = self.command(checkpoint, .1)
            with self.assertRaisesRegex(ValueError, "Persistent training plateau"):
                run_guarded(command, checkpoint)
            progress = checkpoint.with_suffix(".pt.resume")
            self.assertTrue(progress.is_file())
            self.assertLess(int(progress.read_text()), 20)
            report = json.loads(checkpoint.with_suffix(".health.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["progress_preserved"])
            with patch("train_guard.subprocess.Popen") as launch:
                with self.assertRaisesRegex(ValueError, "flagged previously"):
                    run_guarded(command, checkpoint)
                launch.assert_not_called()

    def test_healthy_training_and_completed_resume_preserve_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, self.mocks():
            checkpoint = Path(directory) / "healthy.pt"
            command = self.command(checkpoint, .8)
            with patch("train_guard.final_check", return_value=dict(expected_epochs=20, predicted_classes=10)):
                run_guarded(command, checkpoint)
            before = checkpoint.stat().st_mtime_ns
            report = json.loads(checkpoint.with_suffix(".health.json").read_text())
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["warnings"])
            with patch("train_guard.subprocess.Popen") as launch:
                run_guarded(command, checkpoint)
                launch.assert_not_called()
            self.assertEqual(checkpoint.stat().st_mtime_ns, before)

    def test_keyboard_interrupt_resumes_remaining_epochs(self):
        with tempfile.TemporaryDirectory() as directory, self.mocks():
            checkpoint = Path(directory) / "interrupted.pt"
            command = self.command(checkpoint, .8)
            def interrupt(rows, baseline):
                if rows[-1]["epoch"] == 5:
                    raise KeyboardInterrupt()
                return assess(rows, baseline)
            with patch("train_guard.assess", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run_guarded(command, checkpoint)
            self.assertFalse(checkpoint.with_suffix(".health.json").exists())
            with patch("train_guard.final_check", return_value=dict(expected_epochs=20)):
                run_guarded(command, checkpoint)
            rows = json.loads(checkpoint.with_suffix(".training_history.json").read_text())["epochs"]
            self.assertEqual([r["epoch"] for r in rows], list(range(1, 21)))

    def test_final_collapse_blocks_evaluation_and_preserves_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, self.mocks():
            checkpoint = Path(directory) / "collapsed.pt"
            with patch("train_guard.final_check", side_effect=ValueError("Training collapsed to one predicted class")):
                with self.assertRaisesRegex(ValueError, "collapsed"):
                    run_guarded(self.command(checkpoint, .8), checkpoint)
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(json.loads(checkpoint.with_suffix(".health.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
