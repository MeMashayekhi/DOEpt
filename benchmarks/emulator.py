"""Emulators of the measured vLLM responses and their variance-based importances.

Rules fixed before the main measurements were taken: the response is the log of the mean
end-to-end latency; time to first token and time per output token are secondary; the
settings that matter are the ``K`` with the largest total Sobol' index of the emulator
fitted to the reference runs, which the screening designs never see.
"""

from __future__ import annotations

import warnings

import numpy as np

K = 3
RESPONSES = {"e2e_mean": "latency", "ttft_mean": "TTFT", "tpot_mean": "TPOT"}


def fit_gp(X, y, seed: int, n_restarts: int = 1):
    """A Matern-5/2 GP with one length scale per coordinate and a small noise term."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(X.shape[1], 0.5), length_scale_bounds=(1e-2, 2e1), nu=2.5
    ) + WhiteKernel(1e-4, (1e-8, 1e-1))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return gp.fit(X, y)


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
