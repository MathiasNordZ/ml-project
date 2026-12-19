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


# Keep the original manifest valid and report each accepted revision separately.
SUBMISSION_SOURCES = {
    "portfolio/advanced/train.py": "ad796b7613769052a6d2950a3e32625263ac469e0b2a60bf15b663f55aa4ff71",
    "portfolio/architecture.py": "03addc7907d29dfbe441baa0c68b61e7ddb41ec242ed33a9ab23ac030252866c",
    "portfolio/attacks.py": "3419b77270b2ec262e496e895ad68e67e6cf77c43974bc870b4798e49e968061",
    "portfolio/c_level/gradients.py": "b5da287227419d48f10a5ca224679bc2b81c2d37ec91453e5405ab33a666d66a",
    "portfolio/c_level/report.py": "27547425ed6806c45eaed68d9b1b6058704fce2a757685772d1d47d2f8ca7965",
    "portfolio/evaluate_attacks.py": "6325e39853c62a8e0ab46dd32d9a0bcde02ed51d3a703e45a4d6f8acd758e3fb",
    "portfolio/plot_architecture.py": "6edd934904ad421576fc7af909fe6edc964aea9d5fa26db19667f306b0e84223",
    "portfolio/plot_report.py": "fc03837ec627b04ff8fffda47c6ab7d9da2b9ca693abbda1874f0aa59bae4d3c",
    "portfolio/plot_sensitivity.py": "67890f17dc7a433995595052e069d75befc14896c3e4ee6f722d15fa3c451a57",
    "portfolio/sensitivity.py": "70282f667aa07d55eab40a1e2bc5ab1651bd6400bffab87c78193eafd686f506",
    "scripts/plot_sensitivity.py": "ed7941663a3423b2fb97ef88a3e8e2f173561aada58d8ae8764475dd7050a530",
    "spiking/spiking_layer.py": "20cd17329acdd8368ad9cad19cf807e69fc33b985c296555ce10542b2a632d42",
}


# Keep the historical submission hashes above so both source revisions can
# still be checked against the same archived data and results.
REFACTORED_SOURCES = {
    "portfolio/attacks.py": "97db70417c3ae8b9895f5b232e1a04ccea336c5d7ae67c4c3be8d7a4c505ef02",
    "portfolio/c_level/gradients.py": "fd738c872133ac6b30eb8ff5b12b5c1193d9a3cd4e3e1a50b464a7a6aa409dd0",
    "portfolio/sensitivity.py": "c6fea11ca5b47e55954e3c17a3a2f6aaf38896aa52e6a1ab8b78817d3f98e128",
    "portfolio/train.py": "be2060190fd11e0a8649502ec9ac80f811340f457dc4538fe4867b3a2f29975c",
}


# Exact revisions after removing standalone attribution comments.
COMMENT_CLEANUP_SOURCES = {
    "portfolio/advanced/train.py": "4bdc86f1af157b20713acc34387a2fbc4694f74961b5ef50699f9879848c4b93",
    "portfolio/attacks.py": "bb589d7530c182cae3867271cbbec498adf0a8e6eddfc865134641cdcc4366d5",
    "portfolio/c_level/gradients.py": "1c32a756fe425ea5f07cab200c9dacfb1952cc16fdc8cd996ea267ed354abb14",
    "portfolio/c_level/report.py": "db06e46dfecc61b752f59125a92ab1a24f8a969bc9c610ba359bc6acbc69a3aa",
    "portfolio/evaluate_attacks.py": "4d9f30872ade8a06c378a3208e5db26cfd47ee3e1199888a4b93bb5651b4b77b",
    "portfolio/plot_architecture.py": "6aa4ff43ad5189771eddb0e03a841308cf707d0a34d31d123a6d5bc254fd0274",
    "portfolio/sensitivity.py": "d0df396e340f091dc83d69c1467f2b6c8eb76965363bdd8d72c0bc7f0b6aaa4e",
    "scripts/plot_sensitivity.py": "bc056b8e33921772ee1cf02b0ccddf7843884f04293c804f584987b0bb5d7f08",
    "spiking/spiking_layer.py": "de8a75adeb62cdcfab5e9c6836ea049f766ba853956240f750b8b8746da41220",
}


# Package renaming leaves the historical manifest and saved results unchanged.
RENAMED_SOURCES = {
    "portfolio/__init__.py": "1ffd6475910a7c256634106ec4615ffc333d07d8c90237e954a5b3b2f40e3aac",
    "portfolio/c_level/__init__.py": "412adbc9b368399c98d404216d2975224242d18b5a2b39d65cce9e8cbad0cce5",
    "portfolio/c_level/plot_gradients.py": "fbb4eac0f856caf63214f9f841e4eaf3d3b850f367c14166c4e5c900632e899d",
    "portfolio/c_level/run.py": "edc1d2e9cc81ef82416367f176f7d4ddbc8fbe65a2bf299d0ea02ad022032006",
    "tests/test_c_level.py": "20452cf80de86141d6c5eefaed19fdca3918eae4642c40494ade60962db877eb",
    "tests/test_c_level_cuda.py": "5e3ce9565eaa89418e562755467b0b3fc08657cd3ce145c370c3364a201ba054",
    "tests/test_gradient_plots.py": "84001170d8a9a250f3a74ed35efc8bf3fef581a2e402476f966ae8ce92b3ca78",
    "tests/test_uncertainty_plots.py": "9c9b13b68809fda3fef70c2f41be115cfbb4f6f726cef99b03a8c7025fc68243",
}


# OpenAI Codex recorded the exact revisions with submission comments and
# docstrings. Only these source files gain an additional accepted digest.
DOCUMENTED_SOURCES = {
    "portfolio/advanced/confidence.py": "b54e2fb113879ab625e872b6dd4b72f75953e2b6fda4dd4e5e76cf29df83d271",
    "portfolio/advanced/train.py": "a0cae753b53b1d564b6a2ae2f3eaa831534da0dd0b81df9ea96c23ab1760d35f",
    "portfolio/architecture.py": "8751cf4fd8e79fd5dbc7bea437f83c0104336d374a37c75089f2c32922e92ac0",
    "portfolio/attacks.py": "17cc877b17a3b4f0eb5710b069db1b1fcf0ed6fca31e3fbe09d8f85c5faed331",
    "portfolio/c_level/gradients.py": "7088f715ca5de49cfd372d726ad1784030bc5090491262f49b95da50fb9f1601",
    "portfolio/c_level/report.py": "96575ae5dfd0a5ce08aa24894c54434fd7724f1cefd9a97aa38a05c9360cabd6",
    "portfolio/c_level/run.py": "999cb849b124e7fe4fe3703591093b47162af30cb11df7d8c540d7f924918211",
    "portfolio/evaluate_attacks.py": "f45cc012c939d2fa7a47eb68b8c62cf4e68e78dabe5de83053152a13c96e89f4",
    "portfolio/plot_architecture.py": "9a4f3bb98d35894f3c605611e5268c7af50d62b6c0b8ac7ae4b9044c31483c4a",
    "portfolio/plot_sensitivity.py": "0e61f8e142245c780f3110afafade0452b47e9bb4a85faafa69eb9e052011b76",
    "portfolio/sensitivity.py": "505d5c5d82326209f674f3e6f37ee2c7c84934d4243899ab648b1853393a4d36",
    "spiking/spiking_layer.py": "774cc6bee2ab64a9b7ec505b2545067e7004ba5d531dc82fa7ca1fbe9729d2f4",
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
    revisions = []
    with BASELINE.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = row["path"]
            relative = Path(name)
            if not (relative.parts[0] in ARTIFACTS or name in DEPENDENCIES
                    or relative.suffix in {".py", ".sh"}):
                continue
            path = ROOT / relative
            if not path.exists() and relative.suffix == ".py":
                current = name.replace("portfolio/c_level/", "portfolio/attack_analysis/")
                path = ROOT / current.replace("tests/test_c_level", "tests/test_attack_analysis")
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
            if digest in (SUBMISSION_SOURCES.get(name), REFACTORED_SOURCES.get(name),
                          COMMENT_CLEANUP_SOURCES.get(name), RENAMED_SOURCES.get(name),
                          DOCUMENTED_SOURCES.get(name)):
                revisions.append(name)
                continue
            if (digest, size, count) != (row["sha256"], int(row["bytes"]), int(row["files"])):
                failures.append(f"Changed: {name}")
            checked += count
    if failures:
        raise SystemExit("\n".join(failures))
    if revisions:
        print("Verified source revisions: " + ", ".join(revisions))
    print(f"Verified {checked:,} original experiment, input, source and dependency files.")
    print(f"Confirmed {removed} authorized source removals.")


if __name__ == "__main__":
    main()
