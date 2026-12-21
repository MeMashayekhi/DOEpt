"""Tests of the ARCH meta-experiment in benchmarks/arch (needs the ``arch`` dependency group)."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tensorflow")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "arch"))

import experiment  # noqa: E402
from experiment import get_dataset_json, get_repo_folders, optimize_hyperparameters, validate_hyperparameters  # noqa: E402

from doept import design_table  # noqa: E402

SPACE = {
    "hidden_layers": [2, 3], "batch_size": [16, 32],
    "learning_rate": [0.001, 0.01], "dropout_rate": [0, 0.5],
    "neurons": [4, 8], "activation_first": ["relu", "tanh"],
    "activation": ["relu", "tanh"], "optimizer": ["Adam", "SGD"],
}


def test_packaged_datasets_are_readable(tmp_path):
    _, datasets, _, _ = get_repo_folders("trial", output_dir=tmp_path)
    assert "seeds" in get_dataset_json(datasets)


@pytest.mark.parametrize("is_regression", [False, True])
def test_validate_and_optimize(tmp_path, monkeypatch, is_regression):
    """One small meta-run, end to end, on a synthetic dataset."""
    import json

    import numpy as np
    import pandas as pd

    # This tests the pipeline, not the solver: stay at the starting point. The real solver
    # can end where the categorical columns cannot be decoded, depending on training noise.
    monkeypatch.setattr(experiment, "minimize", lambda fun, x0, **_: SimpleNamespace(x=x0, fun=fun(x0)))
    rng = np.random.default_rng(0)
    target = rng.random(60) if is_regression else rng.integers(0, 2, 60)
    pd.DataFrame({"a": rng.random(60), "b": rng.random(60), "y": target}).to_csv(tmp_path / "data.csv", index=False)
    spec = {
        "dataset_name": "toy", "dataset_file_path": str(tmp_path / "data.csv"), "dataset_column_names": None,
        "datset_header": 0, "dataset_index_col": None, "skiprows": None, "decimal": ".", "sep": ",",
        "target_column_name": ["y"], "input_dimension": 2, "output_dimension": 1 if is_regression else 2,
        "drop_column": False, "redundant_columns": [], "do_onehot_encoding": not is_regression,
        "is_regression": is_regression, "training_idx": None, "test_idx": None,
    }
    datasets = tmp_path / "datasets.json"
    datasets.write_text(json.dumps({"toy": spec}))

    designs = tmp_path / "designs"
    designs.mkdir()
    design_table(SPACE, "pb", seed=0).to_csv(designs / "plackett_burman.csv", index=False)
    pd.DataFrame(
        [{"run": 0, "case_study": "toy", "experimental_design": "plackett_burman", "random_sampling": True}]
    ).to_csv(designs / "meta_experiment.csv", index=False)

    _, _, trial, _ = get_repo_folders("trial", output_dir=tmp_path, designs_dir=designs)
    validate_hyperparameters(designs, trial, datasets, 1, 2, False, False, False, "all")
    optimize_hyperparameters(
        designs, "all", trial, "accuracy", "mse", SPACE, 1, "Nelder-Mead", logging.getLogger("test")
    )

    for method in ("pick_best_sample", "heuristic"):
        assert (trial / "hyp_opt" / method / "metarun_0.csv").exists()
