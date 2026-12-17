# Initial state, before cleanup

Captured on **2026-12-13T21:36:35.317232+00:00**, after read-only inspection and before modifying any existing
project file. The snapshot command itself created `baseline.tsv` in this directory.

- Working directory: `/home/mathias/ml-project`.
- HEAD: `4ffe59127e70734d6cb6d15ca94f391e3ad1e103` (`Work`); branch `main`, one commit ahead of `origin/main`.
- Pre-existing working-tree/index state: `AM AGENTS.md` (empty staged addition,
  populated unstaged instructions). This state is preserved; no staging or commit
  was performed by the cleanup.
- Hashed 46,521 files, 4,371,430,051 bytes: tracked files plus every file under `data/`,
  `checkpoints/`, `results/`, `figures/`, and `logs/`, including ignored files.
- `results/`: 46,228 files, including 44,702 tensor archives; `checkpoints/`:
  53 tensor files and 26 JSON files; `figures/`: 104 files; `logs/`: five logs.
- `ps -eo pid,ppid,lstart,etime,args` showed no local training/evaluation process.
  Remote GPU jobs were not inspected. `nvidia-smi` was not on PATH.
- Four tracked, zero-byte root files (`--dataset`, `--epochs`, `--epsilon`,
  `--output`) all had Git's empty-blob ID
  `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`. No code or shell file-path use
  was found; command-line options with these spellings are unrelated.
- Most generated CSV/JSON/PNG/PDF/PT files are ignored by Git. A clone alone
  does not contain these artifacts. Dependency manifests, legacy evaluation
  scripts, upstream documentation/assets and exploratory outputs coexist.

`baseline.tsv` records original paths, counts, bytes and SHA-256. Files are hashed
individually. A directory row hashes the UTF-8 concatenation of
`<file SHA-256>  <repository-relative POSIX path>\n`, sorted lexicographically by
path, for every file recursively below it. Counts and sizes cover file contents,
not filesystem allocation. Artifact subdirectories have compact directory hashes;
`inputs.tsv` additionally lists each dataset file and checkpoint individually.
The snapshot excludes `.git/`, `.venv/`, IDE state and untracked agent settings.
It records the checkout now, not a proven source revision for historical runs.

The read-only checker verifies original experiment files, datasets, dependencies,
and Python/shell sources against this snapshot:

```bash
.venv/bin/python scripts/verify_snapshot.py
```

It reads approximately 4.37 GB and imports only the standard library. It skips
intentional documentation/ignore changes and the four removed root files. It also
confirms the four later user-authorized source removals listed in
[cleanup.md](cleanup.md), retaining their original hashes in this snapshot.
It does not validate numerical correctness or launch an experiment. New files
inside hashed artifact directories cause a mismatch, as expected for a snapshot;
new files elsewhere are outside this historical baseline.
