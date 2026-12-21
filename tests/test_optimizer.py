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
    [{"strategy": "grid"}, {"design": "nope"}, {"shrink": 0.0}, {"shrink": 1.5}, {"zoom": 1.0}, {"n_init": 5}],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Optimizer(SPACE, 20, **kwargs)
