import numpy as np
import pytest

from doept import Categorical, Integer, Real, Space


def test_shorthand():
    space = Space({"a": (1, 10), "b": [0.0, 1.0], "c": (1e-3, 1.0, "log"), "d": ["x", "y", "z"]})
    a, b, c, d = space.params
    assert isinstance(a, Integer) and (a.low, a.high) == (1, 10)
    assert isinstance(b, Real) and not b.log
    assert isinstance(c, Real) and c.log
    assert isinstance(d, Categorical) and d.choices == ("x", "y", "z")
    assert space.names == ["a", "b", "c", "d"]
    assert list(space.categorical_mask) == [False, False, False, True]


def test_paper_search_space_is_accepted():
    space = Space({"hidden_layers": [2, 10], "learning_rate": [0.0001, 0.6], "optimizer": ["Adam", "SGD"]})
    assert isinstance(space.params[0], Integer)
    assert isinstance(space.params[2], Categorical)


def test_round_trip():
    space = Space({"a": (1, 10), "b": (-2.0, 3.0), "c": (1e-3, 1.0, "log"), "d": ["x", "y", "z"]})
    config = {"a": 7, "b": 0.5, "c": 0.01, "d": "z"}
    back = space.decode(space.encode(config))
    assert back["a"] == 7 and back["d"] == "z"
    assert back["b"] == pytest.approx(0.5) and back["c"] == pytest.approx(0.01)


def test_decode_bounds_and_types():
    space = Space({"a": (1, 10), "c": (1e-3, 1.0, "log"), "d": ["x", "y"]})
    lo, hi = space.decode([0.0, 0.0, 0.0]), space.decode([1.0, 1.0, 1.0])
    assert lo == {"a": 1, "c": pytest.approx(1e-3), "d": "x"}
    assert hi == {"a": 10, "c": pytest.approx(1.0), "d": "y"}
    assert isinstance(lo["a"], int) and isinstance(lo["c"], float)
    assert space.decode([0.0, 0.5, 0.0])["c"] == pytest.approx(np.sqrt(1e-3))


def test_snap_is_idempotent():
    space = Space({"a": (1, 10), "d": ["x", "y", "z"], "r": (0.0, 1.0)})
    u = np.random.default_rng(0).random((20, 3))
    s = space.snap(u)
    np.testing.assert_allclose(space.snap(s), s)
    assert space.decode(s) == space.decode(u)


def test_features_one_hot():
    space = Space({"r": (0.0, 1.0), "d": ["x", "y", "z"]})
    F = space.features([[0.3, 0.9]])
    np.testing.assert_allclose(F, [[0.3, 0, 0, 1]])


@pytest.mark.parametrize(
    "spec",
    [{"a": (1.0, 1.0)}, {"a": (0.0, 1.0, "log")}, {"a": ["x"]}, {"a": ["x", "x"]}, {"a": "abc"}, {}],
)
def test_invalid(spec):
    with pytest.raises((ValueError, TypeError)):
        Space(spec)


def test_unknown_choice():
    space = Space({"d": ["x", "y"]})
    with pytest.raises(ValueError):
        space.encode({"d": "w"})


def test_dsd_centre_runs_stay_distinct_with_three_choices():
    # the two centre runs of a DSD differ only in the categorical column; with three choices
    # both halves contain the middle one, and the runs must not coincide
    from doept.designs import coded_design

    space = Space({"x": (-5.0, 5.0), "n": (1, 20), "act": ["relu", "tanh", "gelu"]})
    for seed in range(20):
        X = coded_design("dsd", space.dim, categorical=space.categorical_mask, seed=seed)
        U = space.snap(space.coded_to_unit(X))
        assert len(np.unique(np.round(U, 9), axis=0)) == len(X)
        assert {space.decode(u)["act"] for u in U} == {"relu", "tanh", "gelu"}


def test_log_bounds_are_exact():
    p = Real("lr", 1e-4, 0.5, log=True)
    assert p.from_unit(0.0) == 1e-4 and p.from_unit(1.0) == 0.5
    space = Space({"lr": (1e-4, 0.5, "log")})
    assert [space.decode(u)["lr"] for u in ([0.0], [1.0])] == [1e-4, 0.5]
