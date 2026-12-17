"""Check saved seed coverage, means and sample SDs without running experiments."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = {0, 1, 2, 3, 4}


def main():
    sensitivity_keys = ["experiment", "dataset", "arch", "method", "epsilon_255",
                        "step_size_255", "attack", "target_budget", "rho", "restarts"]
    families = [(p, sensitivity_keys, "_sd")
                for p in sorted((ROOT / "results/sensitivity").glob("*/summary_*"))]
    families.extend([
        (ROOT / "results/architecture_smallcnn_corrected_v2",
         ["dataset", "method", "arch", "attack", "target_budget"], "_sd"),
        (ROOT / "results/c_level/confidence_report",
         ["dataset", "arch", "method", "attack", "target_budget"], "_std"),
        (ROOT / "results/c_level/gradient_report_v3",
         ["dataset", "arch", "method", "attack", "rho"], "_std"),
    ])
    checked = 0
    for folder, keys, sd_suffix in families:
        per_seed = pd.read_csv(folder / "per_seed.csv")
        saved = pd.read_csv(folder / "aggregate.csv")
        if per_seed.duplicated([*keys, "seed"]).any():
            raise ValueError(f"Duplicate seeds: {folder}")
        groups = per_seed.groupby(keys, dropna=False)
        if not groups.seed.agg(lambda values: set(values) == SEEDS).all():
            raise ValueError(f"Expected seeds 0–4 for every operating point: {folder}")
        for column in saved:
            if not column.endswith("_mean") or column[:-5] not in per_seed:
                continue
            metric = column[:-5]
            for function, target in [("mean", column), ("std", metric + sd_suffix),
                                     ("count", metric + "_n")]:
                if target not in saved:
                    continue
                expected = getattr(groups[metric], function)().rename("expected").reset_index()
                compared = saved[[*keys, target]].merge(
                    expected, on=keys, how="outer", validate="one_to_one", indicator=True)
                if (not compared["_merge"].eq("both").all()
                    or not np.isclose(compared[target], compared.expected, rtol=1e-9,
                                      atol=1e-12, equal_nan=True).all()):
                    raise ValueError(f"Saved aggregate disagrees with per-seed values: {folder}/{target}")
                checked += len(compared)
    print(f"Validated {checked:,} saved aggregate statistics and their five-seed coverage.")


if __name__ == "__main__":
    main()
