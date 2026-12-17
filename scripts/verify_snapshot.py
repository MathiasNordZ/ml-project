"""Read-only check of experiment files against the pre-cleanup snapshot.

Run from any directory with Python 3.12+. No ML packages are imported.
Directory digests include each file's SHA-256 and repository-relative name.
"""

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "docs/reproducibility/baseline.tsv"
ARTIFACTS = {"data", "checkpoints", "results", "figures", "logs"}
DEPENDENCIES = {"requirements.txt", "pyproject.toml", "uv.lock"}
# Explicitly requested removals; retain their original hashes in baseline.tsv.
REMOVED_SOURCES = {
    "models/utils.py",
    "scripts/train_clean.sh",
    "scripts/train_adversarial.sh",
    "scripts/queue_smallcnn_architecture.py",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    failures = []
    checked = 0
    removed = 0
    with BASELINE.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = row["path"]
            relative = Path(name)
            if not (relative.parts[0] in ARTIFACTS or name in DEPENDENCIES
                    or relative.suffix in {".py", ".sh"}):
                continue
            path = ROOT / relative
            if name in REMOVED_SOURCES:
                if path.exists():
                    failures.append(f"Unexpected restored file: {name}")
                else:
                    removed += 1
                continue
            if not path.exists():
                failures.append(f"Missing: {name}")
                continue
            if name.endswith("/"):
                files = sorted((p for p in path.rglob("*") if p.is_file()),
                               key=lambda p: p.relative_to(ROOT).as_posix())
                lines = (f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
                digest = hashlib.sha256("".join(lines).encode()).hexdigest()
                size = sum(p.stat().st_size for p in files)
                count = len(files)
            else:
                digest, size, count = sha256(path), path.stat().st_size, 1
            if (digest, size, count) != (row["sha256"], int(row["bytes"]), int(row["files"])):
                failures.append(f"Changed: {name}")
            checked += count
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {checked:,} original experiment, input, source and dependency files.")
    print(f"Confirmed {removed} authorized source removals.")


if __name__ == "__main__":
    main()
