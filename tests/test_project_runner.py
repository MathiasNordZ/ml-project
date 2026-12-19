"""Protect original artifacts when choosing a report output directory."""
# OpenAI Codex added Git metadata tests for running from an extracted ZIP,
# including extraction inside an unrelated checkout.

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_project import ROOT, git_metadata, new_output


class GitMetadataTests(unittest.TestCase):
    def test_extracted_archive_ignores_parent_checkout(self):
        with tempfile.TemporaryDirectory() as directory, patch("run_project.ROOT", Path(directory)):
            with patch("run_project.subprocess.check_output") as git:
                self.assertEqual(git_metadata(), ("unavailable\n", "unavailable\n"))
                git.assert_not_called()

    def test_missing_executable_in_checkout(self):
        with tempfile.TemporaryDirectory() as directory, patch("run_project.ROOT", Path(directory)):
            (Path(directory) / ".git").mkdir()
            with patch("run_project.subprocess.check_output", side_effect=FileNotFoundError):
                self.assertEqual(git_metadata(), ("unavailable\n", "unavailable\n"))


class ReportOutputTests(unittest.TestCase):
    def test_original_directories_are_rejected(self):
        for directory in ("results", "figures", "checkpoints", "data", "portfolio", "docs"):
            with self.subTest(directory=directory), self.assertRaises(ValueError):
                new_output(ROOT / directory / "must_not_be_created")

    def test_existing_output_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            output = new_output(Path(directory) / "report")
            sentinel = output / "existing.txt"
            sentinel.write_text("preserve")
            with self.assertRaises(FileExistsError):
                new_output(output)
            self.assertEqual(sentinel.read_text(), "preserve")

    def test_symlink_cannot_redirect_output_into_original_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            link = Path(directory) / "redirect"
            link.symlink_to(ROOT / "figures", target_is_directory=True)
            with self.assertRaises(ValueError):
                new_output(link / "must_not_be_created")


if __name__ == "__main__":
    unittest.main()
