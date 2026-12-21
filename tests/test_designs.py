import itertools

import numpy as np
import pytest

from doept import design_table, designs

CONFERENCE_ORDERS = [2, 4, 6, 8, 10, 12, 14, 18, 20, 24, 26, 28, 30, 32, 38, 42, 44, 48, 50]


@pytest.mark.parametrize("m", CONFERENCE_ORDERS)
def test_conference_matrix(m):
    C = designs.conference_matrix(m)
    assert C.shape == (m, m)
    assert not np.diag(C).any()
    np.testing.assert_array_equal(C.T @ C, (m - 1) * np.eye(m))


@pytest.mark.parametrize("m", [16, 22, 34])
def test_conference_orders_not_built(m):
    assert designs.conference_matrix(m) is None


@pytest.mark.parametrize("n", [4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 96])
def test_hadamard(n):
    H = designs.hadamard(n)
    np.testing.assert_array_equal(H.T @ H, n * np.eye(n))
    assert (H[0] == 1).all() and (H[:, 0] == 1).all()


@pytest.mark.parametrize("k,runs", [(3, 4), (7, 8), (8, 12), (11, 12), (12, 16), (19, 20)])
def test_plackett_burman(k, runs):
    X = designs.plackett_burman(k)
    assert X.shape == (runs, k)
    np.testing.assert_array_equal(X.T @ X, runs * np.eye(k))


@pytest.mark.parametrize("k,runs", [(4, 9), (5, 13), (6, 13), (7, 17), (8, 17), (10, 21), (12, 25), (15, 37)])
def test_definitive_screening(k, runs):
    X = designs.definitive_screening(k)
    assert X.shape == (runs, k)
    assert set(np.unique(X)) == {-1.0, 0.0, 1.0}
    gram = X.T @ X
    np.testing.assert_allclose(gram - np.diag(np.diag(gram)), 0)  # main effects orthogonal
    second = np.array([X[:, i] * X[:, j] for i in range(k) for j in range(i, k)])
    np.testing.assert_allclose(second @ X, 0)  # and orthogonal to all second-order effects


def test_definitive_screening_with_categorical_factors():
    cat = [False] * 5 + [True] * 3
    X = designs.definitive_screening(8, cat)
    assert X.shape == (18, 8)  # 2m + 2 runs (Jones and Nachtsheim, 2013)
    assert set(np.unique(X[:, 5:])) == {-1.0, 1.0}
    X1 = np.column_stack([np.ones(len(X)), X])
    gram = X1.T @ X1
    np.testing.assert_allclose(gram[1:6, :] - np.diag(np.diag(gram))[1:6, :], 0)  # continuous: orthogonal
    assert np.abs(gram[6:, [0, 6, 7, 8]] - np.diag(np.diag(gram))[6:, [0, 6, 7, 8]]).max() == 2


@pytest.mark.parametrize("k,runs", [(4, 16), (5, 16), (6, 32), (7, 64), (8, 64), (9, 128), (10, 128), (11, 128)])
def test_fractional_factorial_resolution_v(k, runs):
    X = designs.fractional_factorial(k)
    assert X.shape == (runs, k)
    assert designs.resolution(X) >= 5
    for r in range(1, 5):  # no product of up to four columns is constant
        for combo in itertools.combinations(range(k), r):
            assert abs(np.prod(X[:, combo], axis=1).sum()) < runs


def test_full_factorial():
    X = designs.full_factorial(3)
    assert X.shape == (8, 3)
    assert len({tuple(r) for r in X}) == 8


@pytest.mark.parametrize("name", designs.DESIGNS)
def test_coded_design_by_name(name):
    X = designs.coded_design(name, 5, seed=0)
    assert X.shape[1] == 5
    assert X.min() >= -1 and X.max() <= 1
    if name in ("lhs", "sobol", "random"):
        assert len(X) == designs.design_size("dsd", 5)


def test_randomized_structured_design_keeps_its_properties():
    X = designs.coded_design("dsd", 6, seed=3)
    second = np.array([X[:, i] * X[:, j] for i in range(6) for j in range(i, 6)])
    np.testing.assert_allclose(second @ X, 0)
    P = designs.coded_design("pb", 8, seed=3)
    np.testing.assert_array_equal(P.T @ P, 12 * np.eye(8))


def test_unknown_design():
    with pytest.raises(ValueError):
        designs.coded_design("box_behnken", 3)


@pytest.mark.parametrize(
    "bounds,expected",
    [((-10.0, 10.0), [-10.0, 0.0, 10.0]), ((-9.0, 9.0), [-9.0, 0.0, 9.0]), ((0, 10), [0, 5, 10])],
)
def test_design_levels_cover_the_range(bounds, expected):
    """Bounds near the old code's internal offsets used to collapse levels."""
    table = design_table({"x": bounds, "y": (0.0, 1.0), "z": (0.0, 1.0)}, "dsd")
    assert sorted(table["x"].unique()) == expected


def test_design_table_log_scale_and_shrink():
    table = design_table({"lr": (1e-4, 1.0, "log"), "y": (0.0, 1.0), "z": (0.0, 1.0)}, "dsd")
    np.testing.assert_allclose(sorted(table["lr"].unique()), [1e-4, 1e-2, 1.0])
    small = design_table({"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)}, "dsd", shrink=0.5)
    np.testing.assert_allclose(sorted(small["x"].unique()), [0.25, 0.5, 0.75])


def test_design_table_reaches_every_categorical_choice():
    table = design_table({"x": (0.0, 1.0), "y": (0.0, 1.0), "c": list("abcde")}, "dsd")
    assert set(table["c"]) == set("abcde")
    table = design_table({"x": (0.0, 1.0), "c": ["relu", "tanh"]}, "pb")
    assert set(table["c"]) == {"relu", "tanh"}
