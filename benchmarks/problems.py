"""Benchmark problems.

Synthetic problems are defined on coded coordinates ``z`` in ``[-1, 1]^d`` and shifted so
that the minimum, 0, sits at a random point ``o`` of the instance. ``location`` sets where
``o`` may fall: ``"interior"`` draws it from ``[-0.5, 0.5]^d``, ``"anywhere"`` from
``[-1, 1]^d``. Values are regrets, since the minimum is 0.

Hyperparameter problems tune a scikit-learn ``MLPClassifier`` on datasets shipped with
scikit-learn, so nothing is downloaded. The objective is 1 - mean 3-fold cross-validated
accuracy on a training split; the held-out test error of the chosen configuration is
reported separately.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from doept import Categorical, Integer, Real, Space

SYNTHETIC = ("sphere", "ellipsoid", "rosenbrock", "rastrigin", "ackley", "levy", "sparse", "mixed")
LOCATIONS = {"interior": 0.5, "anywhere": 1.0}
HPO_DATASETS = ("digits", "breast_cancer", "wine", "synthetic")


@dataclass
class Problem:
    name: str
    space: Space
    #: values of unit-cube points (vectorized), or None if only ``evaluate`` is available
    unit_function: Optional[Callable[[np.ndarray], np.ndarray]]
    #: value of one configuration dict
    evaluate: Callable[[dict], float]
    info: dict = field(default_factory=dict)
    #: test error of a configuration (hyperparameter problems only)
    test_error: Optional[Callable[[dict], float]] = None


# ------------------------------------------------------------------ synthetic


def _base(name: str, x: np.ndarray, rng_info: dict) -> np.ndarray:
    d = x.shape[1]
    if name == "sphere":
        return np.sum(x**2, axis=1)
    if name == "ellipsoid":  # rotated, condition number 1e3
        w = 10.0 ** (3.0 * np.arange(d) / max(d - 1, 1))
        y = x @ rng_info["R"].T
        return np.sum(w * y**2, axis=1)
    if name == "rosenbrock":
        y = 1.0 + 2.0 * x
        return np.sum(100.0 * (y[:, 1:] - y[:, :-1] ** 2) ** 2 + (1.0 - y[:, :-1]) ** 2, axis=1)
    if name == "rastrigin":
        y = 3.0 * x
        return 10.0 * d + np.sum(y**2 - 10.0 * np.cos(2 * np.pi * y), axis=1)
    if name == "ackley":
        y = 4.0 * x
        return (
            -20.0 * np.exp(-0.2 * np.sqrt(np.mean(y**2, axis=1)))
            - np.exp(np.mean(np.cos(2 * np.pi * y), axis=1))
            + 20.0
            + np.e
        )
    if name == "levy":
        w = 1.0 + 5.0 * x / 4.0
        head = np.sin(np.pi * w[:, 0]) ** 2
        mid = np.sum((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2), axis=1)
        tail = (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2)
        return head + mid + tail
    if name == "sparse":  # two active coordinates with an interaction, the rest nearly inert
        a, b = rng_info["active"]
        rest = np.delete(x, [a, b], axis=1)
        return x[:, a] ** 2 + 2 * x[:, b] ** 2 + x[:, a] * x[:, b] + 0.01 * np.sum(rest**2, axis=1)
    raise ValueError(name)


def synthetic(name: str, dim: int, instance: int, location: str = "anywhere") -> Problem:
    """A shifted synthetic problem with ``dim`` continuous variables (``mixed`` adds two
    categorical ones: the best numeric point depends on the first)."""
    if name not in SYNTHETIC:
        raise ValueError(f"unknown problem {name!r}")
    rng = np.random.default_rng([SYNTHETIC.index(name), dim, instance, 0 if location == "interior" else 1])
    a = LOCATIONS[location]
    o = rng.uniform(-a, a, dim)
    info = {"R": np.linalg.qr(rng.normal(size=(dim, dim)))[0], "active": rng.choice(dim, 2, replace=False)}
    params = [Real(f"x{i}", -1.0, 1.0) for i in range(dim)]
    if name == "mixed":
        o2 = rng.uniform(-a, a, dim)
        good = (int(rng.integers(2)), int(rng.integers(3)))
        params += [Categorical("c0", ("a", "b")), Categorical("c1", ("p", "q", "r"))]
        space = Space(params)

        def unit_function(U):
            Z = 2.0 * U[:, :dim] - 1.0
            c0 = (U[:, dim] >= 0.5).astype(int)
            c1 = np.minimum((U[:, dim + 1] * 3).astype(int), 2)
            centre = np.where(c0[:, None] == good[0], o, o2)
            base = np.sum((Z - centre) ** 2, axis=1)
            return base + 0.5 * (c0 != good[0]) + 0.25 * np.abs(c1 - good[1])

        # the minimum is 0 at (o, good)
    else:
        space = Space(params)

        def unit_function(U):
            return _base(name, (2.0 * U - 1.0) - o, info)

    def evaluate(config):
        return float(unit_function(space.encode(config)[None, :])[0])

    return Problem(
        name=name,
        space=space,
        unit_function=unit_function,
        evaluate=evaluate,
        info={"dim": dim, "instance": instance, "location": location},
    )


# ------------------------------------------------------------------ hyperparameters

MLP_SPACE = Space(
    [
        Integer("layers", 1, 4),
        Integer("neurons", 16, 256, log=True),
        Real("learning_rate_init", 1e-4, 0.5, log=True),
        Real("alpha", 1e-7, 1e-1, log=True),
        Integer("batch_size", 16, 256, log=True),
        Real("momentum", 0.5, 0.99),
        Categorical("activation", ("relu", "tanh")),
        Categorical("solver", ("adam", "sgd")),
    ]
)


def _dataset(name: str, seed: int):
    from sklearn import datasets

    if name == "digits":
        return datasets.load_digits(return_X_y=True)
    if name == "breast_cancer":
        return datasets.load_breast_cancer(return_X_y=True)
    if name == "wine":
        return datasets.load_wine(return_X_y=True)
    if name == "synthetic":
        return datasets.make_classification(
            n_samples=1500, n_features=20, n_informative=8, n_redundant=4, n_classes=3, flip_y=0.03, random_state=seed
        )
    raise ValueError(name)


def hpo(dataset: str, instance: int, max_iter: int = 30) -> Problem:
    """Tune an MLP on ``dataset``; ``instance`` sets the train/test split, folds and seeds."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = _dataset(dataset, instance)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=instance)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=instance).split(X_tr, y_tr))

    def model(c, n_rows):
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(int(c["neurons"]),) * int(c["layers"]),
                activation=c["activation"],
                solver=c["solver"],
                learning_rate_init=float(c["learning_rate_init"]),
                alpha=float(c["alpha"]),
                batch_size=min(int(c["batch_size"]), n_rows),
                momentum=float(c["momentum"]),
                max_iter=max_iter,
                random_state=instance,
            ),
        )

    def fit_score(c, Xa, ya, Xb, yb):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                m = model(c, len(ya)).fit(Xa, ya)
                pred = m.predict(Xb)
            except (ValueError, FloatingPointError, OverflowError):  # diverged
                return float("nan")
        return float(np.mean(pred != yb))

    def evaluate(c):
        errs = [fit_score(c, X_tr[a], y_tr[a], X_tr[b], y_tr[b]) for a, b in folds]
        return float(np.mean(errs)) if np.all(np.isfinite(errs)) else float("nan")

    def test_error(c):
        return fit_score(c, X_tr, y_tr, X_te, y_te)

    return Problem(
        name=f"mlp-{dataset}",
        space=MLP_SPACE,
        unit_function=None,
        evaluate=evaluate,
        test_error=test_error,
        info={"dataset": dataset, "instance": instance, "n_train": len(y_tr), "n_test": len(y_te)},
    )
