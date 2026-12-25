"""Rank parameters by importance from a few runs, and problems with known active parameters.

Every ranking function takes unit-cube points ``U``, values ``y`` (smaller is better) and the
mask of categorical columns, and returns one score per parameter (larger is more important).
"""

from __future__ import annotations

import warnings

import numpy as np


def main_effects(U, y, cat):
    """Absolute least-squares main effects of the coded levels, over the range [-1, 1]."""
    X = 2.0 * np.asarray(U) - 1.0
    A = np.column_stack([np.ones(len(X)), X])
    return np.abs(np.linalg.lstsq(A, np.asarray(y, float), rcond=None)[0][1:])


def _optuna_importance(U, y, cat, evaluator):
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    d = U.shape[1]
    dists = {f"p{j}": CategoricalDistribution((0, 1)) if cat[j] else FloatDistribution(0.0, 1.0) for j in range(d)}
    study = optuna.create_study()
    study.add_trials([
        optuna.trial.create_trial(
            params={f"p{j}": int(u[j] >= 0.5) if cat[j] else float(u[j]) for j in range(d)},
            distributions=dists, value=float(v))
        for u, v in zip(U, y)
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = optuna.importance.get_param_importances(study, evaluator=evaluator)
    return np.array([imp.get(f"p{j}", 0.0) for j in range(d)])


def fanova(U, y, cat, seed=0):
    from optuna.importance import FanovaImportanceEvaluator

    return _optuna_importance(U, y, cat, FanovaImportanceEvaluator(seed=seed))


def ped_anova(U, y, cat, seed=0):
    from optuna.importance import PedAnovaImportanceEvaluator

    return _optuna_importance(U, y, cat, PedAnovaImportanceEvaluator())


RANKERS = {"main": main_effects, "fanova": fanova, "ped": ped_anova}


def top_k(scores, k, rng):
    """Indices of the ``k`` largest scores, ties broken at random."""
    s = np.asarray(scores, float)
    return set(np.lexsort((rng.random(len(s)), -s))[:k].tolist())


def screening_problem(kind: str, d: int, n_active: int, rng, noise: float = 0.1):
    """A noisy function of ``d`` parameters of which ``n_active`` matter.

    ``"monotone"``: linear effects of size 0.5 to 1 with random signs. ``"interior"``: each
    active parameter is a parabola whose minimum is uniform on the middle half of its range,
    so its effect over the whole range is small. Both add one interaction between two active
    parameters. ``noise`` is relative to the standard deviation of the signal.
    """
    active = rng.choice(d, n_active, replace=False)
    w = rng.uniform(0.5, 1.0, n_active) * rng.choice([-1.0, 1.0], n_active)
    o = rng.uniform(-0.5, 0.5, n_active)
    g = rng.uniform(-0.5, 0.5)

    def signal(U):
        Z = 2.0 * np.asarray(U)[:, active] - 1.0
        base = Z @ w if kind == "monotone" else ((Z - o) ** 2) @ np.abs(w)
        return base + g * Z[:, 0] * Z[:, 1]

    sd = float(np.std(signal(rng.random((2000, d)))))
    return (lambda U: signal(U) + rng.normal(0.0, noise * sd, len(U))), set(active.tolist())
