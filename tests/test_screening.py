import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from emulator import sobol_indices  # noqa: E402
from screening import main_effects, screening_problem, top_k  # noqa: E402

from doept.designs import definitive_screening  # noqa: E402


def test_dsd_main_effects_are_not_biased_by_curvature():
    X = definitive_screening(8)
    b = np.array([1.0, -0.7, 0, 0, 0, 0, 0, 0])
    y = X @ b + 3 * X[:, 2] ** 2 + 2 * X[:, 3] * X[:, 4]
    np.testing.assert_allclose(main_effects((X + 1) / 2, y, None), np.abs(b), atol=1e-9)


@pytest.mark.parametrize("kind", ["monotone", "interior"])
def test_only_active_parameters_change_the_signal(kind):
    f, active = screening_problem(kind, 8, 3, np.random.default_rng(0), noise=0.0)
    _, total = sobol_indices(f, 8, n=512)
    assert top_k(total, 3, np.random.default_rng(0)) == active
    assert np.allclose(np.delete(total, list(active)), 0)


def test_sobol_indices_of_an_additive_function():
    first, total = sobol_indices(lambda U: 3 * U[:, 0] + U[:, 1], 3, n=4096)
    np.testing.assert_allclose(first, [0.9, 0.1, 0.0], atol=0.02)
    np.testing.assert_allclose(total, [0.9, 0.1, 0.0], atol=0.02)
