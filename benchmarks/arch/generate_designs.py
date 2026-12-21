"""Writes the designs of the ARCH meta-experiment as CSV files.

Run from the repository root::

    uv run python benchmarks/arch/generate_designs.py [--designs-dir benchmarks/designs] [--seed 0]

Files that already exist are kept, so the designs used for the 2024 paper (if present) are
not overwritten. The designs now come from ``doept.design_table``; the fractional factorial
is a true resolution V design, which the paper's 64-run design was not.
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd

from doept import design_table

HYPERPARAMETERS = {
    "hidden_layers": [2, 10], "batch_size": [32, 256],
    "learning_rate": [0.0001, 0.6], "dropout_rate": [0.0, 0.5],
    "neurons": [50, 200], "activation_first": ["relu", "tanh"],
    "activation": ["relu", "tanh"], "optimizer": ["Adam", "SGD"],
}

META_FACTORS = {
    "case_study": [
        "balance_scale", "banknote_authentication", "blood_transformation",
        "climate", "contraceptive_method_choice",
        "electricity_grid_stability_regression",
        "letter_recognition", "magic_gamma_telescope",
        "parkinsons_telemonitoring",
        "red_wine_quality", "seeds", "spambase", "wall_following_robot",
        "white_wine_quality", "wholesale_customers",
    ],
    "experimental_design": [
        "plackett_burman", "definitive_screening", "fractional_factorial_v", "random_design", "full_factorial",
    ],
    "random_sampling": [True, False],
}

DESIGNS = {  # file name -> doept design name
    "plackett_burman": "pb",
    "definitive_screening": "dsd",
    "fractional_factorial_v": "ff5",
    "random_design": "random",
    "full_factorial": "full",
}
RANDOM_DESIGN_RUNS = 64


def write(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        print(f"kept {path}")
        return
    frame.to_csv(path, index=False)
    print(f"wrote {path} ({len(frame)} runs)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs-dir", type=Path, default=Path("benchmarks/designs"))
    parser.add_argument("--seed", type=int, default=0, help="randomizes run order and the random design")
    args = parser.parse_args()
    args.designs_dir.mkdir(parents=True, exist_ok=True)

    for file_name, name in DESIGNS.items():
        n_runs = RANDOM_DESIGN_RUNS if name == "random" else None
        table = design_table(HYPERPARAMETERS, name, n_runs=n_runs, seed=args.seed, randomize=True)
        table["run"] = range(len(table))
        write(table, args.designs_dir / f"{file_name}.csv")

    meta = pd.DataFrame(list(itertools.product(*META_FACTORS.values())), columns=list(META_FACTORS))
    meta.insert(0, "run", range(len(meta)))
    write(meta, args.designs_dir / "meta_experiment.csv")


if __name__ == "__main__":
    main()
