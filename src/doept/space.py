"""Search spaces.

Every parameter is mapped to one coordinate of the unit cube ``[0, 1]``. Designs are built
in coded units ``[-1, 1]`` (low level -1, centre 0, high level +1) and mapped to the unit
cube with ``u = (c + 1) / 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence, Union

import numpy as np

__all__ = ["Real", "Integer", "Categorical", "Space", "Parameter"]


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("parameter names must be non-empty strings")
    return name


def _check_range(name: str, low, high, log: bool) -> None:
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name}: bounds must be finite")
    if not low < high:
        raise ValueError(f"{name}: low must be smaller than high")
    if log and low <= 0:
        raise ValueError(f"{name}: a log-scale parameter needs low > 0")


@dataclass(frozen=True)
class Real:
    """A continuous parameter in ``[low, high]``, on a log scale when ``log=True``."""

    name: str
    low: float
    high: float
    log: bool = False

    def __post_init__(self):
        _check_name(self.name)
        _check_range(self.name, self.low, self.high, self.log)

    def _scale(self, value):
        return np.log(value) if self.log else np.asarray(value, dtype=float)

    def from_unit(self, u):
        lo, hi = self._scale(float(self.low)), self._scale(float(self.high))
        v = lo + np.clip(u, 0.0, 1.0) * (hi - lo)
        v = np.exp(v) if self.log else v
        # the ends of the range exactly, without rounding errors of the log scale
        v = np.where(np.asarray(u) <= 0.0, self.low, np.where(np.asarray(u) >= 1.0, self.high, v))
        return np.clip(v, self.low, self.high)

    def to_unit(self, value):
        lo, hi = self._scale(float(self.low)), self._scale(float(self.high))
        return np.clip((self._scale(np.asarray(value, dtype=float)) - lo) / (hi - lo), 0.0, 1.0)

    def snap(self, u):
        return np.clip(u, 0.0, 1.0)

    def to_python(self, v):
        return float(v)


@dataclass(frozen=True)
class Integer:
    """An integer parameter in ``[low, high]`` (both included), on a log scale when ``log=True``."""

    name: str
    low: int
    high: int
    log: bool = False

    def __post_init__(self):
        _check_name(self.name)
        _check_range(self.name, self.low, self.high, self.log)
        if int(self.low) != self.low or int(self.high) != self.high:
            raise ValueError(f"{self.name}: integer bounds must be whole numbers")

    def _real(self):
        return Real(self.name, float(self.low), float(self.high), self.log)

    def from_unit(self, u):
        return np.clip(np.rint(self._real().from_unit(u)), self.low, self.high).astype(int)

    def to_unit(self, value):
        return self._real().to_unit(value)

    def snap(self, u):
        return self.to_unit(self.from_unit(u))

    def to_python(self, v):
        return int(v)


def _plain(value):
    """NumPy scalars as Python ones, so that a choice has the same ``repr`` in both forms."""
    return value.item() if isinstance(value, np.generic) else value


@dataclass(frozen=True)
class Categorical:
    """A parameter taking one of ``choices``, which can be any objects, tuples included.

    The unit interval is split into ``len(choices)`` equal buckets. Designs place the low
    level (-1) in the first choice and the high level (+1) in the last; a three-level design
    column uses the middle choice for the centre (0). Designs are made for two-level
    factors, so with more than three choices a design only reaches some of them; the
    sequential strategies reach them all.
    """

    name: str
    choices: tuple

    def __post_init__(self):
        _check_name(self.name)
        object.__setattr__(self, "choices", tuple(_plain(c) for c in self.choices))
        if len(self.choices) < 2:
            raise ValueError(f"{self.name}: a categorical parameter needs at least two choices")
        if len(set(map(repr, self.choices))) != len(self.choices):
            raise ValueError(f"{self.name}: choices must be distinct")

    @property
    def k(self) -> int:
        return len(self.choices)

    def index(self, u):
        return np.minimum((np.clip(u, 0.0, 1.0) * self.k).astype(int), self.k - 1)

    def from_unit(self, u):
        idx = self.index(u)
        if np.ndim(idx) == 0:
            return self.choices[int(idx)]
        return [self.choices[i] for i in idx]

    def to_unit(self, value):
        """Unit coordinate of one choice. Choices are compared by ``repr``: 1, 1.0 and True differ."""
        try:
            idx = [repr(c) for c in self.choices].index(repr(_plain(value)))
        except ValueError as err:
            raise ValueError(f"{self.name}: {value!r} is not one of {self.choices}") from err
        return (idx + 0.5) / self.k

    def snap(self, u):
        return (self.index(u) + 0.5) / self.k

    def to_python(self, v):
        return v


Parameter = Union[Real, Integer, Categorical]


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _from_shorthand(name: str, spec: Any) -> Parameter:
    """Build a parameter from the dictionary shorthand.

    ``(low, high)`` or ``[low, high]`` with two numbers is a range: integer when both are
    integers, real otherwise. A third element ``"log"`` after numbers puts it on a log
    scale. Any other sequence is a list of categorical choices; use :class:`Categorical` for
    a choice between two numbers.
    """
    if isinstance(spec, (Real, Integer, Categorical)):
        if spec.name != name:
            raise ValueError(f"parameter {spec.name!r} is listed under the key {name!r}")
        return spec
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Iterable):
        raise ValueError(f"{name}: give (low, high), (low, high, 'log') or a list of choices")
    spec = list(spec)
    log = len(spec) == 3 and isinstance(spec[2], str) and spec[2] == "log" and any(map(_is_number, spec[:2]))
    bounds = spec[:2] if log else spec
    if len(bounds) == 2 and all(_is_number(b) for b in bounds):
        lo, hi = sorted(bounds)
        if all(isinstance(b, (int, np.integer)) for b in bounds):
            return Integer(name, int(lo), int(hi), log)
        return Real(name, float(lo), float(hi), log)
    if log:
        raise ValueError(f"{name}: 'log' needs two numeric bounds")
    return Categorical(name, tuple(spec))


class Space:
    """An ordered collection of parameters.

    Build it from parameter objects or from a mapping in shorthand::

        Space({"lr": (1e-4, 0.5, "log"), "layers": (1, 4), "act": ["relu", "tanh"]})
    """

    def __init__(self, params: Union[Mapping[str, Any], Sequence[Parameter], "Space"]):
        if isinstance(params, Space):
            params = params.params
        if isinstance(params, Mapping):
            params = [_from_shorthand(k, v) for k, v in params.items()]
        self.params: tuple = tuple(params)
        if not self.params:
            raise ValueError("a space needs at least one parameter")
        for p in self.params:
            if not isinstance(p, (Real, Integer, Categorical)):
                raise TypeError(f"unknown parameter type: {p!r}")
        names = [p.name for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")

    def __len__(self) -> int:
        return len(self.params)

    def __iter__(self):
        return iter(self.params)

    def __repr__(self) -> str:
        return f"Space({list(self.params)!r})"

    @property
    def names(self) -> list:
        return [p.name for p in self.params]

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def categorical_mask(self) -> np.ndarray:
        return np.array([isinstance(p, Categorical) for p in self.params])

    @property
    def numeric_columns(self) -> list:
        """Columns of :meth:`features` that hold the numeric parameters, in order."""
        out, start = [], 0
        for p in self.params:
            if isinstance(p, Categorical):
                start += p.k
            else:
                out.append(start)
                start += 1
        return out

    def decode(self, u) -> Union[dict, list]:
        """Unit-cube point(s) to configuration dict(s)."""
        u = np.asarray(u, dtype=float)
        single = u.ndim == 1
        u = np.atleast_2d(u)
        if u.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} coordinates, got {u.shape[1]}")
        cols = [p.from_unit(u[:, j]) for j, p in enumerate(self.params)]
        out = [{p.name: p.to_python(cols[j][i]) for j, p in enumerate(self.params)} for i in range(len(u))]
        return out[0] if single else out

    def encode(self, configs) -> np.ndarray:
        """Configuration dict(s) to unit-cube point(s)."""
        single = isinstance(configs, Mapping)
        configs = [configs] if single else list(configs)
        u = np.empty((len(configs), self.dim))
        for i, c in enumerate(configs):
            missing = [n for n in self.names if n not in c]
            if missing:
                raise KeyError(f"configuration is missing {missing}")
            u[i] = [p.to_unit(c[p.name]) for p in self.params]
        return u[0] if single else u

    def snap(self, u) -> np.ndarray:
        """Move unit-cube points to the canonical point of the configuration they decode to."""
        u = np.array(u, dtype=float, copy=True)
        flat = np.atleast_2d(u)
        for j, p in enumerate(self.params):
            flat[:, j] = p.snap(flat[:, j])
        return flat.reshape(u.shape)

    def coded_to_unit(self, coded) -> np.ndarray:
        """Coded design units ``[-1, 1]`` to the unit cube.

        A categorical parameter with more than two choices splits its choices into a low
        half and a high half: runs at the low level cycle through the low half, runs at the
        high level through the high half and centre runs take the middle choice, so a design
        reaches every choice.
        """
        coded = np.atleast_2d(np.asarray(coded, dtype=float))
        U = np.clip((coded + 1.0) / 2.0, 0.0, 1.0)
        options = {}  # column -> per-run choices allowed by the run's level
        for j, p in enumerate(self.params):
            if isinstance(p, Categorical) and p.k > 2:
                half = (p.k + 1) // 2
                groups = {-1: list(range(half)), 1: list(range(p.k - half, p.k)), 0: list(range(p.k))}
                counters = {-1: 0, 1: 0}
                options[j] = []
                for i, c in enumerate(coded[:, j]):
                    level = -1 if c < 0 else (1 if c > 0 else 0)
                    if level == 0:
                        idx = p.k // 2
                    else:
                        group = groups[level]
                        idx = group[counters[level] % len(group)]
                        counters[level] += 1
                    U[i, j] = (idx + 0.5) / p.k
                    options[j].append(groups[level])
        if options:
            # The halves share the middle choice when k is odd, so two runs that differ only in
            # such a parameter (the two centre runs of a DSD, for one) can coincide; a repeated
            # run takes another choice allowed by its level, when one makes it new.
            seen = set()
            for i in range(len(U)):
                if tuple(np.round(U[i], 12)) in seen:
                    for j, opts in options.items():
                        k = self.params[j].k
                        old = U[i, j]
                        for idx in opts[i]:
                            U[i, j] = (idx + 0.5) / k
                            if tuple(np.round(U[i], 12)) not in seen:
                                break
                        else:
                            U[i, j] = old
                            continue
                        break
                seen.add(tuple(np.round(U[i], 12)))
        return U

    def features(self, u) -> np.ndarray:
        """Model inputs: numeric coordinates as they are, categorical ones one-hot encoded."""
        u = np.atleast_2d(np.asarray(u, dtype=float))
        cols = []
        for j, p in enumerate(self.params):
            if isinstance(p, Categorical):
                cols.append(np.eye(p.k)[p.index(u[:, j])])
            else:
                cols.append(u[:, j : j + 1])
        return np.hstack(cols)


def as_space(space) -> Space:
    return space if isinstance(space, Space) else Space(space)
