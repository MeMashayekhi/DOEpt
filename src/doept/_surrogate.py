"""Gaussian-process surrogate and acquisition function for the ``"bo"`` strategy.

The kernel is Matern-5/2 with one length scale per input. Its parameters are not fixed at
their best fit: expected improvement is averaged over draws from their posterior (Snoek,
Larochelle and Adams, 2012), and its logarithm is maximized with gradients (LogEI; Ament et
al., 2023).

A parameter vector ``theta`` holds the log length scales, the log signal variance and the log
noise variance. Arrays of several vectors have shape ``(models, inputs + 2)``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erfcx, log_ndtr, logsumexp
from scipy.stats import norm, yeojohnson

#: GPs averaged by default
N_MODELS = 16
_STEPS = 60  # Metropolis steps of each chain
_LOG_NOISE_MIN = np.log(1e-6)  # keeps the covariance matrices well conditioned


def transform(y: np.ndarray) -> np.ndarray:
    """Values after the power transform that makes them closest to normal, with mean 0 and
    variance 1. It keeps a few very bad runs from dominating the fit."""

    def standard(v):
        return (v - v.mean()) / v.std()

    z = standard(np.asarray(y, dtype=float))
    with np.errstate(all="ignore"):
        t = yeojohnson(z)[0]
        t = standard(t)
    return t if np.isfinite(t).all() else z


def _prior(d: int):
    """Means and standard deviations of the normal priors of ``theta``; inputs lie in [0, 1]."""
    return np.r_[np.zeros(d), 0.0, np.log(1e-3)], np.r_[np.ones(d), 1.0, 2.0]


def _matern(r2: np.ndarray) -> np.ndarray:
    a = np.sqrt(5.0 * np.maximum(r2, 0.0))
    return (1.0 + a + a * a / 3.0) * np.exp(-a)


class _Posterior:
    """Log posterior density of ``theta`` given inputs ``X`` and values ``z``."""

    def __init__(self, X: np.ndarray, z: np.ndarray):
        self.z, self.eye = z, np.eye(len(z))
        self.sq = (X[:, None, :] - X[None, :, :]) ** 2
        self.mean, self.sd = _prior(X.shape[1])

    def negative(self, t: np.ndarray):
        """Minus the log density of one ``theta``, and its gradient."""
        d, w = len(t) - 2, np.exp(-2.0 * t[:-2])
        a = np.sqrt(5.0 * (self.sq @ w))
        e, s, noise = np.exp(-a), np.exp(t[d]), np.exp(t[d + 1])
        K = s * (1.0 + a + a * a / 3.0) * e
        c = cho_factor(K + (noise + 1e-10) * self.eye, lower=True)
        alpha = cho_solve(c, self.z)
        G = np.outer(alpha, alpha) - cho_solve(c, self.eye)
        grad = np.empty(d + 2)
        grad[:d] = 0.5 * np.einsum("ij,ijk->k", G * (s * 5.0 / 3.0 * (1.0 + a) * e), self.sq) * w
        grad[d], grad[d + 1] = 0.5 * np.sum(G * K), 0.5 * noise * np.trace(G)
        q = (t - self.mean) / self.sd
        value = 0.5 * self.z @ alpha + np.log(np.diag(c[0])).sum() + 0.5 * q @ q
        return value, q / self.sd - grad

    def log_density(self, T: np.ndarray) -> np.ndarray:
        """Log density of every row of ``T``."""
        d = T.shape[1] - 2
        r2 = np.moveaxis(self.sq @ np.exp(-2.0 * T[:, :d]).T, -1, 0)
        K = np.exp(T[:, d])[:, None, None] * _matern(r2)
        L = np.linalg.cholesky(K + (np.exp(T[:, d + 1]) + 1e-10)[:, None, None] * self.eye)
        v = np.linalg.solve(L, np.broadcast_to(self.z[:, None], (len(T), len(self.z), 1)))[..., 0]
        logdet = np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
        q = (T - self.mean) / self.sd
        return -0.5 * np.sum(v * v, axis=1) - logdet - 0.5 * np.sum(q * q, axis=1)


def best_theta(post: _Posterior) -> np.ndarray:
    """The most probable ``theta``."""
    bounds = [(-5.0, 5.0)] * (len(post.mean) - 1) + [(_LOG_NOISE_MIN, 1.0)]
    return minimize(post.negative, post.mean, jac=True, method="L-BFGS-B", bounds=bounds).x


def sample_theta(post: _Posterior, start: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """The last states of ``n`` Metropolis chains started around ``start``."""
    T = start + rng.normal(0.0, 0.3, (n, len(start)))
    T[:, -1] = np.maximum(T[:, -1], _LOG_NOISE_MIN)
    f = post.log_density(T)
    for _ in range(_STEPS):
        move = rng.random(T.shape) < max(0.3, 2.0 / T.shape[1])
        new = T + move * rng.normal(0.0, 0.5, T.shape) * post.sd
        ok = new[:, -1] >= _LOG_NOISE_MIN
        g = np.where(ok, post.log_density(np.where(ok[:, None], new, T)), -np.inf)
        accept = np.log(rng.random(n)) < g - f
        T[accept], f[accept] = new[accept], g[accept]
    return T


def log_h(z: np.ndarray) -> np.ndarray:
    """log(pdf(z) + z cdf(z)) of the standard normal, accurate for very negative ``z``."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    near, far = z > -1.0, z < -1e5
    mid = ~(near | far)
    out[near] = np.log(norm.pdf(z[near]) + z[near] * norm.cdf(z[near]))
    m = z[mid]
    out[mid] = norm.logpdf(m) + np.log1p(m * erfcx(-m / np.sqrt(2.0)) * np.sqrt(np.pi / 2.0))
    out[far] = norm.logpdf(z[far]) - 2.0 * np.log(-z[far])
    return out


class LogEI:
    """Log of the expected improvement below ``best``, averaged over the GPs in ``thetas``."""

    def __init__(self, X: np.ndarray, z: np.ndarray, thetas: np.ndarray, best: float):
        d = X.shape[1]
        self.X, self.best = X, best
        self.scale, self.signal = np.exp(-thetas[:, :d]), np.exp(thetas[:, d])
        S = X * self.scale[:, None, :]
        self.S, self.S2 = S, np.sum(S * S, axis=2)
        r2 = self.S2[:, :, None] + self.S2[:, None, :] - 2.0 * S @ np.swapaxes(S, 1, 2)
        noise = np.exp(thetas[:, d + 1]) + 1e-10
        K = self.signal[:, None, None] * _matern(r2) + noise[:, None, None] * np.eye(len(X))
        self.inverse = np.linalg.inv(K)
        self.alpha = self.inverse @ z

    def _moments(self, C: np.ndarray):
        Q = C * self.scale[:, None, :]
        r2 = np.sum(Q * Q, axis=2)[:, :, None] + self.S2[:, None, :] - 2.0 * Q @ np.swapaxes(self.S, 1, 2)
        k = self.signal[:, None, None] * _matern(r2)
        v = k @ self.inverse
        mu = np.einsum("mcn,mn->mc", k, self.alpha)
        sd = np.sqrt(np.maximum(self.signal[:, None] - np.sum(k * v, axis=2), 1e-12))
        return r2, v, mu, sd

    def __call__(self, C: np.ndarray) -> np.ndarray:
        _, _, mu, sd = self._moments(C)
        return logsumexp(np.log(sd) + log_h((self.best - mu) / sd), axis=0) - np.log(len(self.signal))

    def with_gradient(self, x: np.ndarray):
        """Value and gradient at one point."""
        r2, v, mu, sd = self._moments(x[None])
        r2, v, mu, sd = r2[:, 0], v[:, 0], mu[:, 0], sd[:, 0]
        a = np.sqrt(5.0 * np.maximum(r2, 0.0))
        slope = -self.signal[:, None] * 5.0 / 3.0 * (1.0 + a) * np.exp(-a)
        dk = slope[:, :, None] * (x - self.X) * self.scale[:, None, :] ** 2  # models, points, inputs
        dmu = np.einsum("mnk,mn->mk", dk, self.alpha)
        dsd = -np.einsum("mnk,mn->mk", dk, v) / sd[:, None]
        u = (self.best - mu) / sd
        log_ei = np.log(sd) + log_h(u)
        each = np.exp(norm.logpdf(u) - log_ei)[:, None] * dsd - np.exp(log_ndtr(u) - log_ei)[:, None] * dmu
        total = logsumexp(log_ei)
        return total - np.log(len(sd)), np.exp(log_ei - total) @ each


def propose(X: np.ndarray, y: np.ndarray, space, seen: set, rng: np.random.Generator, n_models: int = N_MODELS):
    """Next point (unit cube) to evaluate.

    ``X`` and ``y`` are the evaluated points and their values, smaller is better; points in
    ``seen`` (as rounded tuples) are not proposed again. ``n_models`` GPs are averaged; 0 uses
    only the most probable one.
    """
    d, z = X.shape[1], transform(y)
    F = space.features(X)
    post = _Posterior(F, z)
    theta = best_theta(post)
    thetas = sample_theta(post, theta, n_models, rng) if n_models else theta[None]
    acq = LogEI(F, z, thetas, z.min())

    # random points and points near the best runs, then gradient ascent from the most promising
    order = np.argsort(z)[:5]
    near = [np.clip(X[i] + rng.normal(0.0, s, (50, d)), 0.0, 1.0) for i in order for s in (0.1, 0.02)]
    cand = space.snap(np.vstack([rng.random((1000, d))] + near))
    score = acq(space.features(cand))
    numeric = ~space.categorical_mask
    columns = space.numeric_columns
    polished = []
    for i in np.argsort(-score)[:4]:
        f = space.features(cand[i])[0]

        def negative(u, f=f):
            x = f.copy()
            x[columns] = u
            value, grad = acq.with_gradient(x)
            return -value, -grad[columns]

        if numeric.any():
            u = cand[i].copy()
            u[numeric] = minimize(negative, u[numeric], jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * numeric.sum(),
                                  options=dict(maxiter=50)).x
            polished.append(u)
    if polished:
        polished = space.snap(np.array(polished))
        cand, score = np.vstack([cand, polished]), np.r_[score, acq(space.features(polished))]
    for i in np.argsort(-score):
        if tuple(np.round(cand[i], 9)) not in seen:
            return cand[i]
    return space.snap(rng.random(d))
