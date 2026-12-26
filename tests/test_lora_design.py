import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from run_lora import COMBINED, SPACE, CombinedSpace, initial_design  # noqa: E402

BASE = dict(learning_rate=1e-4, rank=8, scale=1.0, dropout=0.1, batch_size=8, weight_decay=0.01, num_layers=16,
            warmup=0.1)
LR = SPACE.names.index("learning_rate")


def test_settings_with_the_same_product_share_the_combined_coordinate():
    space = CombinedSpace(COMBINED["sym+bo"])
    same = [BASE, BASE | {"learning_rate": 5e-5, "scale": 2.0}, BASE | {"learning_rate": 2e-4, "rank": 4}]
    x = space.features(space.encode(same))[:, LR]
    np.testing.assert_allclose(x, x[0])
    plain = CombinedSpace(COMBINED["lhs+bo"])
    np.testing.assert_allclose(plain.features(plain.encode(same)), SPACE.features(SPACE.encode(same)))


def test_initial_designs():
    n = 10
    for method, others in COMBINED.items():
        U = initial_design(CombinedSpace(others), method, n, seed=0)
        assert U.shape == (n, SPACE.dim)
        assert sorted((U[:, LR] * n).astype(int)) == list(range(n))  # still a Latin hypercube
    space = CombinedSpace(COMBINED["sym+bo"])
    reference = np.sort(space.combined(np.random.default_rng(1).random((20_000, SPACE.dim))))

    def intervals(method):  # equally likely intervals of the combined coordinate with a run
        U = initial_design(CombinedSpace(COMBINED[method]), method, n, seed=0)
        return len(set((np.searchsorted(reference, space.combined(U)) * n // len(reference)).tolist()))

    assert intervals("sym+bo") >= 8 and intervals("sym+bo") > intervals("lhs+bo")
