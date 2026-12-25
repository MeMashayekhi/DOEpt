"""Emulators of the measured vLLM responses and their variance-based importances.

Rules fixed before the main measurements were taken: the response is the log of the mean
end-to-end latency; time to first token and time per output token are secondary; the
settings that matter are the ``K`` with the largest total Sobol' index of the emulator
fitted to the reference runs, which the screening designs never see.
"""

from __future__ import annotations

import warnings

import numpy as np

from doept._surrogate import fit_gp

K = 3
RESPONSES = {"e2e_mean": "latency", "ttft_mean": "TTFT", "tpot_mean": "TPOT"}


class Emulator:
    """``kind`` is ``"gp"`` (Matern-5/2 Gaussian process) or ``"trees"`` (extremely randomized trees)."""

    def __init__(self, space, U, y, kind="gp", seed=0):
        self.space, self.kind = space, kind
        X = space.features(np.asarray(U))
        if kind == "gp":
            self.model = fit_gp(X, np.asarray(y), seed=seed, n_restarts=2)
        else:
            from sklearn.ensemble import ExtraTreesRegressor

            self.model = ExtraTreesRegressor(500, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(X, y)

    def __call__(self, U):
        U = np.atleast_2d(U)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.model.predict(self.space.features(self.space.snap(U)))


def cv_r2(space, U, y, kind="gp", folds=10, seed=0) -> float:
    """Cross-validated R^2 of the emulator."""
    y = np.asarray(y, float)
    fold = np.random.default_rng(seed).permutation(len(y)) % folds
    pred = np.empty(len(y))
    for f in range(folds):
        pred[fold == f] = Emulator(space, U[fold != f], y[fold != f], kind, seed)(U[fold == f])
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def sobol_indices(f, d: int, n: int = 2048, seed=0):
    """First-order and total Sobol' indices of ``f`` on the unit cube (Saltelli and Jansen)."""
    from scipy.stats import qmc

    AB = qmc.Sobol(2 * d, seed=seed).random(n)
    A, B = AB[:, :d], AB[:, d:]
    fa, fb = f(A), f(B)
    var = np.var(np.concatenate([fa, fb]))
    first, total = np.empty(d), np.empty(d)
    for j in range(d):
        C = A.copy()
        C[:, j] = B[:, j]
        fc = f(C)
        first[j] = np.mean(fb * (fc - fa)) / var
        total[j] = 0.5 * np.mean((fa - fc) ** 2) / var
    return first, total
