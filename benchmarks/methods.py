"""Baselines of the LLM study: random search and TPE.

Both spend exactly ``budget`` evaluations; ``evaluate`` maps a configuration to a value to
minimize.
"""

from __future__ import annotations

import math
from typing import Callable

from doept import Categorical, Integer, Optimizer


def random_search(space, evaluate: Callable, budget: int, seed: int) -> None:
    opt = Optimizer(space, budget, design="random", strategy="none", n_init=budget, seed=seed)
    while not opt.done:
        c = opt.ask()
        opt.tell(c, evaluate(c))


def tpe(space, evaluate: Callable, budget: int, seed: int) -> None:
    """The tree-structured Parzen estimator of Optuna with its defaults."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    from optuna.trial import TrialState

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
    for _ in range(budget):
        trial = study.ask(dists)
        v = evaluate(dict(trial.params))
        if math.isfinite(v):
            study.tell(trial, v)
        else:
            study.tell(trial, state=TrialState.FAIL)
