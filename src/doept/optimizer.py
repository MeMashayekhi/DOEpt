"""Black-box optimization that starts from an experimental design.

An :class:`Optimizer` first evaluates a design (a definitive screening design by default),
then continues with one of three strategies until the budget is spent:

``"none"``
    Stop after the design and return its best run (the ARCH procedure).
``"bo"``
    Bayesian optimization: a Gaussian process with expected improvement.
``"zoom"``
    Sequential designs: a new design of the same kind, centred on the best point so far,
    over a box that shrinks by the factor ``zoom`` at every stage. Categorical parameters
    are held at their best levels after the first design.

Use :func:`minimize` or :func:`maximize` for a function you can call, or :meth:`Optimizer.ask`
and :meth:`Optimizer.tell` to run the evaluations yourself, for example in parallel.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ._surrogate import propose
from .designs import _STRUCTURED, _canonical, coded_design, design_size
from .space import Space, as_space

__all__ = ["STRATEGIES", "OptimizeResult", "Optimizer", "maximize", "minimize"]

#: Strategies after the initial design.
STRATEGIES = ("none", "bo", "zoom")


@dataclass
class OptimizeResult:
    """Outcome of an optimization run.

    Attributes:
        x: best configuration found.
        fun: its value.
        x_iters: every configuration evaluated, in order.
        func_vals: their values (``nan`` for failed evaluations).
        n_evals: number of evaluations.
        n_init: number of runs in the initial design.
    """

    x: Optional[dict]
    fun: float
    x_iters: list = field(repr=False)
    func_vals: np.ndarray = field(repr=False)
    n_evals: int
    n_init: int
    design: str
    strategy: str

    def to_dataframe(self):
        """The evaluations as a ``pandas.DataFrame`` (needs pandas)."""
        import pandas as pd

        frame = pd.DataFrame(self.x_iters)
        frame["value"] = self.func_vals
        frame.index.name = "evaluation"
        return frame


def _key(u: np.ndarray) -> tuple:
    return tuple(np.round(np.asarray(u, dtype=float), 9))


class Optimizer:
    """Ask-and-tell optimizer that starts from an experimental design.

    Args:
        space: a :class:`~doept.Space` or a mapping in shorthand, e.g.
            ``{"lr": (1e-4, 0.5, "log"), "layers": (1, 4), "act": ["relu", "tanh"]}``.
        budget: total number of evaluations. Defaults to the size of the initial design, which
            leaves nothing for the ``"bo"`` and ``"zoom"`` strategies; they warn about it.
        design: initial design, one of ``"dsd"`` (definitive screening, default), ``"pb"``
            (Plackett-Burman), ``"ff5"`` (fractional factorial, resolution V), ``"full"``
            (two-level full factorial), ``"lhs"``, ``"sobol"`` or ``"random"``.
        strategy: ``"bo"`` (default), ``"zoom"`` or ``"none"``.
        n_init: runs of a space-filling initial design (default: the size of a DSD).
        zoom: factor by which the box shrinks at each stage of the ``"zoom"`` strategy.
        n_models: by default (0), the ``"bo"`` strategy uses the best-fitting Gaussian process;
            a positive number averages over that many, drawn from the posterior of the kernel
            parameters. Averaging is slower and was not better in our benchmarks.
        maximize: maximize instead of minimize.
        seed: seed or ``numpy.random.Generator``; the design is randomized with it.
    """

    def __init__(
        self,
        space,
        budget: Optional[int] = None,
        *,
        design: str = "dsd",
        strategy: str = "bo",
        n_init: Optional[int] = None,
        zoom: float = 0.5,
        n_models: int = 0,
        maximize: bool = False,
        seed=None,
    ):
        self.space: Space = as_space(space)
        self.design = _canonical(design)
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose one of {STRATEGIES}")
        self.strategy = strategy
        if self.design in _STRUCTURED and n_init is not None:
            raise ValueError(f"n_init does not apply to the structured design {self.design!r}")
        if not 0.0 < zoom < 1.0:
            raise ValueError("zoom must be in (0, 1)")
        self.zoom = float(zoom)
        if int(n_models) < 0:
            raise ValueError("n_models must not be negative")
        self.n_models = int(n_models)
        self.maximize = bool(maximize)
        self._rng = np.random.default_rng(seed)
        self._cat = self.space.categorical_mask

        init = self._initial_design(n_init)
        self.budget = len(init) if budget is None else int(budget)
        if self.budget < 1:
            raise ValueError("budget must be positive")
        if budget is None and strategy != "none":
            warnings.warn(
                f"no budget given: only the {len(init)} runs of the {self.design} design are evaluated and "
                f"strategy {strategy!r} is not used; set budget, or strategy='none' for the design alone",
                stacklevel=2,
            )
        if len(init) > self.budget:
            warnings.warn(
                f"the {self.design} design has {len(init)} runs but the budget is {self.budget}; "
                "a random subset of the runs is used",
                stacklevel=2,
            )
            init = init[np.sort(self._rng.choice(len(init), self.budget, replace=False))]
        self.n_init = len(init)
        self._queue = [u for u in init]
        self._seen = {_key(u) for u in init}
        self._pending: list = []  # (key of the configuration, point), asked but not told
        self._radius = 1.0
        self._U: list = []
        self._y: list = []  # internal values: smaller is better, nan for failures
        self._configs: list = []
        self._values: list = []  # values as reported by the user

    # ------------------------------------------------------------------ design stages

    def _initial_design(self, n_init: Optional[int]) -> np.ndarray:
        X = coded_design(
            self.design, self.space.dim, n_runs=n_init, categorical=self._cat, seed=self._rng, randomize=True
        )
        U = self.space.snap(self.space.coded_to_unit(X))
        _, first = np.unique(np.round(U, 9), axis=0, return_index=True)
        return U[np.sort(first)]

    def _zoom_stage(self) -> list:
        num = ~self._cat
        best = self._best_index()
        centre = self._U[best] if best is not None else np.full(self.space.dim, 0.5)
        self._radius *= self.zoom
        r = self._radius
        k = int(num.sum())
        if k == 0:
            return []
        name = self.design if self.design in _STRUCTURED else "dsd"
        if name in ("full", "ff5") and design_size(name, k) > 4 * design_size("dsd", k):
            name = "dsd"
        Z = coded_design(name, k, seed=self._rng, randomize=True)
        box_centre = np.clip(2.0 * centre[num] - 1.0, -1.0 + r, 1.0 - r) if r < 1 else np.zeros(k)
        pts = np.tile(centre, (len(Z), 1))
        pts[:, num] = (box_centre + r * Z + 1.0) / 2.0
        pts = self.space.snap(pts)
        out = []
        for u in pts:
            key = _key(u)
            if key not in self._seen:
                self._seen.add(key)
                out.append(u)
        room = self.remaining
        if len(out) > room:
            idx = np.sort(self._rng.choice(len(out), room, replace=False))
            out = [out[i] for i in idx]
        return out

    # ------------------------------------------------------------------ ask / tell

    @property
    def remaining(self) -> int:
        """Evaluations that can still be asked for."""
        return self.budget - len(self._y) - len(self._pending)

    @property
    def done(self) -> bool:
        """True when the budget is spent, or the design is finished with ``strategy="none"``."""
        if self.remaining <= 0:
            return True
        return self.strategy == "none" and not self._queue

    def _model_data(self):
        U = np.array(self._U + [u for _, u in self._pending])
        y = np.array(self._y, dtype=float)
        finite = np.isfinite(y)
        fill = np.max(y[finite]) if finite.any() else 0.0
        y = np.where(finite, y, fill)
        lie = np.min(y) if len(y) else 0.0  # constant liar for points not yet told
        return U, np.concatenate([y, np.full(len(self._pending), lie)])

    def _random_unseen(self) -> np.ndarray:
        for _ in range(100):
            u = self.space.snap(self._rng.random(self.space.dim))
            if _key(u) not in self._seen:
                return u
        return u

    def _next(self) -> Optional[np.ndarray]:
        if self._queue:
            return self._queue.pop(0)
        if self.strategy == "none":
            return None
        if self.strategy == "zoom":
            self._queue = self._zoom_stage()
            if self._queue:
                return self._queue.pop(0)
            return self._random_unseen()
        U, y = self._model_data()
        if len(self._y) < 2 or np.ptp(y) == 0:
            return self._random_unseen()
        try:
            return propose(U, y, self.space, self._seen, self._rng, self.n_models)
        except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - degenerate fits
            return self._random_unseen()

    def _point(self, config) -> np.ndarray:
        """Canonical point of a configuration. ``ask`` and ``tell`` both match configurations by it:
        for a range far from zero it differs from the proposed point by rounding errors."""
        return self.space.snap(self.space.encode(config))

    def ask(self, n: Optional[int] = None):
        """Next configuration to evaluate, or a list of at most ``n`` of them.

        The list is shorter when the budget or the design ends first. Configurations repeat
        only when a finite space has no new ones left.

        Raises:
            RuntimeError: when the budget is spent or the design is finished.
        """
        count = 1 if n is None else int(n)
        out = []
        for _ in range(count):
            if self.done:
                break
            u = self._next()
            if u is None:
                break
            config = self.space.decode(u)
            self._seen.add(_key(u))
            self._pending.append((_key(self._point(config)), u))
            out.append(config)
        if n is None:
            if not out:
                raise RuntimeError("nothing left to ask: the budget is spent or the design is finished")
            return out[0]
        return out

    def tell(self, config, value) -> None:
        """Report the value of a configuration, or of a list of configurations.

        A value that is ``None``, ``nan`` or infinite marks a failed evaluation; the surrogate
        treats it as the worst value seen.
        """
        if isinstance(config, dict):
            config, value = [config], [value]
        for c, v in zip(config, value, strict=True):
            u = self._point(c)
            key = _key(u)
            asked = next((i for i, (k, _) in enumerate(self._pending) if k == key), None)
            if asked is not None:
                del self._pending[asked]
            self._seen.add(key)
            v = float("nan") if v is None else float(v)
            v = v if math.isfinite(v) else float("nan")
            self._U.append(u)
            self._configs.append(self.space.decode(u))
            self._values.append(v)
            self._y.append(-v if self.maximize else v)

    # ------------------------------------------------------------------ results

    def _best_index(self) -> Optional[int]:
        y = np.array(self._y, dtype=float)
        if not np.isfinite(y).any():
            return None
        return int(np.nanargmin(y))

    def result(self) -> OptimizeResult:
        """The evaluations so far and the best of them."""
        best = self._best_index()
        return OptimizeResult(
            x=None if best is None else dict(self._configs[best]),
            fun=float("nan") if best is None else self._values[best],
            x_iters=[dict(c) for c in self._configs],
            func_vals=np.array(self._values, dtype=float),
            n_evals=len(self._values),
            n_init=self.n_init,
            design=self.design,
            strategy=self.strategy,
        )


def minimize(
    func: Callable[[dict], Any],
    space,
    budget: Optional[int] = None,
    *,
    design: str = "dsd",
    strategy: str = "bo",
    n_init: Optional[int] = None,
    zoom: float = 0.5,
    n_models: int = 0,
    seed=None,
    callback: Optional[Callable[[OptimizeResult], Any]] = None,
    catch: tuple = (),
    maximize: bool = False,
) -> OptimizeResult:
    """Minimize ``func`` over ``space`` within ``budget`` evaluations.

    ``func`` takes a configuration dict and returns a number. Exceptions listed in ``catch``
    mark the evaluation as failed instead of stopping the run. ``callback`` is called with
    the result so far after every evaluation; returning ``True`` stops the run. The other
    arguments are those of :class:`Optimizer`.

    Example::

        from doept import minimize
        res = minimize(lambda c: (c["x"] - 1) ** 2 + (c["y"] + 2) ** 2,
                       {"x": (-5.0, 5.0), "y": (-5.0, 5.0)}, budget=30, seed=0)
        res.x, res.fun
    """
    opt = Optimizer(
        space,
        budget,
        design=design,
        strategy=strategy,
        n_init=n_init,
        zoom=zoom,
        n_models=n_models,
        maximize=maximize,
        seed=seed,
    )
    while not opt.done:
        config = opt.ask()
        try:
            value = func(config)
        except catch:
            value = float("nan")
        opt.tell(config, value)
        if callback is not None and callback(opt.result()) is True:
            break
    return opt.result()


def maximize(func: Callable[[dict], Any], space, budget: Optional[int] = None, **kwargs) -> OptimizeResult:
    """Maximize ``func``; the same arguments as :func:`minimize`."""
    return minimize(func, space, budget, maximize=True, **kwargs)
