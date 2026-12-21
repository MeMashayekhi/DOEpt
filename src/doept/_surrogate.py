"""Gaussian-process surrogate and expected improvement for the ``"bo"`` strategy."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm, rankdata


def copula_transform(y: np.ndarray) -> np.ndarray:
    """Map values to standard-normal scores by rank, so outliers do not dominate the fit."""
    y = np.asarray(y, dtype=float)
    return norm.ppf(rankdata(y) / (len(y) + 1.0))


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float) -> np.ndarray:
    sigma = np.maximum(sigma, 1e-12)
    z = (best - mu) / sigma
    return sigma * (z * norm.cdf(z) + norm.pdf(z))


def fit_gp(X: np.ndarray, y: np.ndarray, seed: int, n_restarts: int = 1):
    """A Matern-5/2 GP with one length scale per coordinate and a small noise term."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    d = X.shape[1]
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(d, 0.5), length_scale_bounds=(1e-2, 2e1), nu=2.5
    ) + WhiteKernel(1e-4, (1e-8, 1e-1))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=n_restarts, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        gp.fit(X, y)
    return gp


def propose(
    X: np.ndarray,
    y: np.ndarray,
    snap,
    seen: set,
    features,
    rng: np.random.Generator,
    n_random: int = 2000,
    n_local: int = 500,
) -> np.ndarray:
    """Next point (unit cube) by expected improvement over random and local candidates.

    ``X`` and ``y`` are the evaluated points and their values, smaller is better. ``snap``
    maps unit-cube points to the configurations they decode to, ``features`` maps them to
    model inputs, and points in ``seen`` (as rounded tuples) are not proposed again.
    """
    d = X.shape[1]
    z = copula_transform(y)
    gp = fit_gp(features(X), z, seed=int(rng.integers(2**31 - 1)))
    order = np.argsort(z)[: min(5, len(z))]
    local = [
        np.clip(X[i] + rng.normal(0.0, s, size=(n_local // (2 * len(order)) + 1, d)), 0.0, 1.0)
        for i in order
        for s in (0.1, 0.02)
    ]
    cand = snap(np.vstack([rng.random((n_random, d))] + local))
    keys = [tuple(np.round(c, 9)) for c in cand]
    keep = np.array([k not in seen for k in keys])
    if not keep.any():
        return snap(rng.random(d))
    cand = cand[keep]
    mu, sd = gp.predict(features(cand), return_std=True)
    return cand[int(np.argmax(expected_improvement(mu, sd, z.min())))]
