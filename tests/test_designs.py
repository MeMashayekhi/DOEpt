from pathlib import Path

import pandas as pd
import pytest

import doept

SPACE = {
    "hidden_layers": [2, 10], "batch_size": [32, 256],
    "learning_rate": [0.0001, 0.6], "dropout_rate": [0, 0.5],
    "neurons": [50, 200], "activation_first": ["relu", "tanh"],
    "activation": ["relu", "tanh"], "optimizer": ["Adam", "SGD"],
}
PAPER_DESIGNS = Path(__file__).resolve().parents[1] / "benchmarks" / "designs"


def rows(frame):
    """Rows without the run order, which is shuffled in the paper designs."""
    frame = frame.drop(columns="run")[sorted(SPACE)]
    return frame.sort_values(sorted(SPACE)).reset_index(drop=True)


@pytest.mark.parametrize(
    "name",
    ["plackett_burman", "definitive_screening", "fractional_factorial_v", "full_factorial"],
)
def test_matches_paper_design(tmp_path, name):
    generate = getattr(doept, f"generate_{name.removesuffix('_v')}_design")
    design = generate(dict(SPACE), design_dir=tmp_path)
    paper = PAPER_DESIGNS / f"{name}.csv"
    if not paper.exists():
        pytest.skip("the paper designs are not stored in git")
    expected = pd.read_csv(paper)
    pd.testing.assert_frame_equal(rows(design), rows(expected), check_dtype=False)


def test_random_design_stays_in_bounds(tmp_path):
    design = doept.generate_random_design(dict(SPACE), num_runs=16, design_dir=tmp_path)
    assert len(design) == 16
    assert (tmp_path / "random_design.csv").exists()
    assert design["batch_size"].between(32, 256).all()
    assert set(design["optimizer"]) <= {"Adam", "SGD"}
