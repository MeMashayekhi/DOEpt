import math

import numpy as np
import pytest

from doept import Optimizer, maximize, minimize

SPACE = {"x": (-5.0, 5.0), "y": (-5.0, 5.0), "n": (1, 20), "act": ["relu", "tanh", "gelu"]}


def objective(c):
    return (c["x"] - 1.3) ** 2 + (c["y"] + 2.1) ** 2 + 0.05 * abs(c["n"] - 7) + (0.0 if c["act"] == "tanh" else 3.0)


@pytest.mark.parametrize("strategy", ["bo", "zoom"])
@pytest.mark.parametrize("design", ["dsd", "pb", "lhs"])
def test_minimize_spends_the_budget_and_improves(strategy, design):
    res = minimize(objective, SPACE, 30, design=design, strategy=strategy, seed=0)
    assert res.n_evals == 30
    assert len(res.x_iters) == 30 == len(res.func_vals)
    assert res.fun == pytest.approx(np.nanmin(res.func_vals))
    assert res.fun < np.nanmin(res.func_vals[: res.n_init]) or res.fun < 1.0
    assert len({tuple(sorted(c.items())) for c in res.x_iters}) == 30  # no repeated points


def test_bo_beats_random_search_on_average():
    rng = np.random.default_rng(0)
    space = {f"x{i}": (-1.0, 1.0) for i in range(4)}

    def sphere(c):
        return sum((v - 0.37) ** 2 for v in c.values())

    ours = [minimize(sphere, space, 30, seed=s).fun for s in range(4)]
    rand = [min(sphere({k: rng.uniform(-1, 1) for k in space}) for _ in range(30)) for _ in range(4)]
    assert np.median(ours) < np.median(rand)


def test_design_only():
    res = minimize(objective, SPACE, design="dsd", strategy="none", seed=1)
    assert res.n_evals == res.n_init == 9 + 1  # DSD for 4 factors with a categorical one
    assert res.strategy == "none"


def test_budget_smaller_than_design_warns():
    with pytest.warns(UserWarning):
        res = minimize(objective, SPACE, 5, design="dsd", strategy="none", seed=1)
    assert res.n_evals == 5


def test_seed_reproducible():
    a = minimize(objective, SPACE, 15, seed=4)
    b = minimize(objective, SPACE, 15, seed=4)
    assert a.x_iters == b.x_iters


def test_maximize():
    res = maximize(lambda c: -objective(c), SPACE, 20, seed=0)
    assert res.fun == pytest.approx(np.nanmax(res.func_vals))


def test_failures_and_catch():
    def flaky(c):
        if c["x"] > 3:
            raise FloatingPointError("diverged")
        return objective(c)

    res = minimize(flaky, SPACE, 20, seed=0, catch=(FloatingPointError,))
    assert res.n_evals == 20
    assert math.isfinite(res.fun)
    with pytest.raises(FloatingPointError):
        minimize(flaky, {"x": (4.0, 5.0)}, 5, seed=0)


def test_ask_tell_batch_and_pending():
    opt = Optimizer(SPACE, 25, seed=0)
    batch = opt.ask(4)
    assert len(batch) == 4 and opt.remaining == 21
    opt.tell(batch, [1.0, float("nan"), None, 2.0])
    assert opt.result().fun == 1.0
    while not opt.done:
        more = opt.ask(3)  # continues past the design with pending points
        opt.tell(more, [objective(c) for c in more])
    assert opt.result().n_evals == 25
    with pytest.raises(RuntimeError):
        opt.ask()


def test_callback_stops():
    res = minimize(objective, SPACE, 30, seed=0, callback=lambda r: r.n_evals >= 12)
    assert res.n_evals == 12


def test_to_dataframe():
    pytest.importorskip("pandas")
    frame = minimize(objective, SPACE, 12, seed=0).to_dataframe()
    assert list(frame.columns) == ["x", "y", "n", "act", "value"]
    assert len(frame) == 12


@pytest.mark.parametrize(
    "kwargs",
    [{"strategy": "grid"}, {"design": "nope"}, {"zoom": 1.0}, {"n_init": 5}],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Optimizer(SPACE, 20, **kwargs)


@pytest.mark.parametrize("strategy", ["bo", "zoom"])
def test_tuple_and_numpy_choices(strategy):
    space = {"hidden": [(64, 64), (128, 64), (32,)], "lr": np.logspace(-4, -1, 4), "x": (0.0, 1.0)}
    res = minimize(lambda c: len(c["hidden"]) + c["lr"] + c["x"], space, 16, strategy=strategy, seed=0)
    assert res.n_evals == 16
    assert isinstance(res.x["hidden"], tuple)


@pytest.mark.parametrize("strategy", ["bo", "zoom"])
def test_batches_stay_within_the_budget_when_the_space_is_exhausted(strategy):
    opt = Optimizer({"a": ["p", "q"], "b": ["r", "s"]}, 8, strategy=strategy, seed=0)
    batch = opt.ask(20)
    assert len(batch) == 8 and opt.done
    assert len({tuple(c.values()) for c in batch}) == 4  # all four configurations, then repeats
    opt.tell(batch, range(8))
    assert opt.result().n_evals == 8 and not opt._pending


@pytest.mark.parametrize("strategy", ["bo", "zoom"])
def test_ranges_far_from_zero_use_the_whole_budget(strategy):
    space = {"t": (1.7e9, 1.7e9 + 10.0), "y": (0.0, 1.0)}
    res = minimize(lambda c: c["y"] + (c["t"] - 1.7e9), space, 20, strategy=strategy, seed=0)
    assert res.n_evals == 20


def test_results_told_out_of_order():
    opt = Optimizer(SPACE, 20, seed=0)
    batch = opt.ask(6)
    opt.tell(batch[::-1], [objective(c) for c in batch[::-1]])
    assert not opt._pending and opt.remaining == 14
    opt.tell({"x": 0.1, "y": 0.2, "n": 3, "act": "relu"}, 1.0)  # never asked for: counts as well
    assert opt.remaining == 13


def test_n_models_through_minimize():
    space = {"x": (0.0, 1.0), "y": (0.0, 1.0)}
    res = minimize(lambda c: (c["x"] - 0.3) ** 2 + c["y"], space, 11, n_models=3, seed=0)
    assert res.n_evals == 11
    with pytest.raises(ValueError):
        minimize(lambda c: c["x"], space, 11, n_models=-1)


def test_no_budget_warns_unless_only_the_design_is_wanted(recwarn):
    minimize(objective, SPACE, strategy="none", seed=0)
    assert not recwarn
    with pytest.warns(UserWarning, match="no budget"):
        res = minimize(objective, SPACE, seed=0)
    assert res.n_evals == res.n_init
