"""Optimization methods compared in the benchmarks.

Every method spends exactly ``budget`` evaluations and returns the configurations and
values in evaluation order. Space-filling starts use as many runs as the DSD for the same
space, so all two-stage methods switch to their second stage at the same point.
"""

from __future__ import annotations

import math
from typing import Callable

from doept import DEFAULT_SHRINK, Optimizer
from doept.designs import design_size

#: name -> (initial design, strategy, shrink); "random", "sobol" and "tpe" are special
METHODS = {
    "random": ("random", "none", 1.0),
    "sobol": ("sobol", "none", 1.0),
    "tpe": (None, None, None),
    "dsd+bo": ("dsd", "bo", 1.0),
    "dsd-s+bo": ("dsd", "bo", None),  # default shrink
    "lhs+bo": ("lhs", "bo", 1.0),
    "sobol+bo": ("sobol", "bo", 1.0),
    "random+bo": ("random", "bo", 1.0),
    "pb-s+bo": ("pb", "bo", None),
    "dsd+zoom": ("dsd", "zoom", 1.0),
    "dsd-s+zoom": ("dsd", "zoom", None),
    "lhs+zoom": ("lhs", "zoom", 1.0),
    "lhs-s+bo": ("lhs", "bo", DEFAULT_SHRINK),  # LHS shrunk like the DSD, to separate design and shrinkage
}


def n_init(space) -> int:
    return design_size("dsd", space.dim, space.categorical_mask)


def _run_doept(name, space, evaluate: Callable, budget: int, seed: int):
    design, strategy, shrink = METHODS[name]
    kwargs = {}
    if design in ("random", "sobol", "lhs"):
        kwargs["n_init"] = budget if strategy == "none" else n_init(space)
    opt = Optimizer(space, budget, design=design, strategy=strategy, shrink=shrink, seed=seed, **kwargs)
    configs, values = [], []
    while not opt.done:
        c = opt.ask()
        v = evaluate(c)
        opt.tell(c, v)
        configs.append(c)
        values.append(v)
    return configs, values


def _run_tpe(space, evaluate: Callable, budget: int, seed: int):
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    from optuna.trial import TrialState

    from doept import Categorical, Integer

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    dists = {}
    for p in space.params:
        if isinstance(p, Categorical):
            dists[p.name] = CategoricalDistribution(p.choices)
        elif isinstance(p, Integer):
            dists[p.name] = IntDistribution(p.low, p.high, log=p.log)
        else:
            dists[p.name] = FloatDistribution(p.low, p.high, log=p.log)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    configs, values = [], []
    for _ in range(budget):
        trial = study.ask(dists)
        c = dict(trial.params)
        v = evaluate(c)
        if math.isfinite(v):
            study.tell(trial, v)
        else:
            study.tell(trial, state=TrialState.FAIL)
        configs.append(c)
        values.append(v)
    return configs, values


def run(name: str, space, evaluate: Callable, budget: int, seed: int):
    """Run method ``name``; returns (configurations, values) in evaluation order."""
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {list(METHODS)}")
    if name == "tpe":
        return _run_tpe(space, evaluate, budget, seed)
    return _run_doept(name, space, evaluate, budget, seed)
