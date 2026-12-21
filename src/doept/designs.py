"""Experimental designs in coded units.

Every generator returns an ``(n_runs, n_factors)`` array with levels in ``[-1, 1]``:
-1 is the low level, +1 the high level and 0 the centre. :func:`coded_design` builds any of
them by name and can randomize the assignment of factors to columns, the signs of the
columns and the run order. :func:`design_table` turns a design into configurations of a
search space.

Constructions
-------------
* Conference matrices (definitive screening): Paley's construction over GF(q) for prime
  powers q = p or p^2 or p^3; order 2 directly.
* Hadamard matrices (Plackett-Burman): Sylvester doubling and Paley's constructions I
  and II.
* Regular two-level fractional factorials of a given resolution: a search over
  generators, checked so that no product of fewer than ``resolution`` columns is
  constant.
"""

from __future__ import annotations

import itertools
import warnings
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from .space import as_space

__all__ = [
    "DESIGNS",
    "coded_design",
    "conference_matrix",
    "definitive_screening",
    "design_size",
    "design_table",
    "fractional_factorial",
    "full_factorial",
    "hadamard",
    "latin_hypercube",
    "plackett_burman",
    "random_design",
    "resolution",
    "shrink_coded",
    "sobol",
]

#: Names accepted by :func:`coded_design`.
DESIGNS = ("dsd", "pb", "ff5", "full", "lhs", "sobol", "random")
_STRUCTURED = {"dsd", "pb", "ff5", "full"}
_ALIASES = {
    "definitive_screening": "dsd",
    "plackett_burman": "pb",
    "fractional_factorial": "ff5",
    "fractional_factorial_v": "ff5",
    "full_factorial": "full",
    "latin_hypercube": "lhs",
    "random_design": "random",
}


# --------------------------------------------------------------------------------------
# Finite fields GF(p^k), k <= 3: enough for Paley constructions of the orders used here.
# --------------------------------------------------------------------------------------


def _prime_power(q: int) -> Optional[tuple]:
    """Return (p, k) with q = p**k for a prime p, or None."""
    if q < 2:
        return None
    for p in range(2, int(q**0.5) + 1):
        if q % p == 0:
            k, r = 0, q
            while r % p == 0:
                r //= p
                k += 1
            return (p, k) if r == 1 else None
    return (q, 1)


def _poly_mul_mod(a: tuple, b: tuple, mod: tuple, p: int) -> tuple:
    """Multiply polynomials (coefficient tuples, lowest degree first) modulo a monic ``mod``."""
    k = len(mod) - 1
    prod = [0] * (2 * k - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            prod[i + j] = (prod[i + j] + ai * bj) % p
    for deg in range(len(prod) - 1, k - 1, -1):
        c = prod[deg]
        if c:
            for t in range(k + 1):
                prod[deg - k + t] = (prod[deg - k + t] - c * mod[t]) % p
    return tuple(prod[:k])


@lru_cache(maxsize=None)
def _quadratic_character(q: int):
    """Elements of GF(q) as tuples, a subtraction function and the quadratic character."""
    pk = _prime_power(q)
    if pk is None or pk[0] == 2:
        raise ValueError(f"{q} is not an odd prime power")
    p, k = pk
    if k > 3:
        raise ValueError(f"GF({q}) is not supported (degree {k} > 3)")
    elems = list(itertools.product(range(p), repeat=k))
    if k == 1:
        mod = (0, 1)  # x: multiplication is plain multiplication modulo p
        squares = {((a * a) % p,) for a in range(1, p)}
    else:
        # A monic polynomial of degree 2 or 3 is irreducible iff it has no root.
        for low in itertools.product(range(p), repeat=k):
            mod = tuple(low) + (1,)
            if all(sum(c * x**i for i, c in enumerate(mod)) % p for x in range(p)):
                break
        squares = {_poly_mul_mod(e, e, mod, p) for e in elems if any(e)}

    def sub(a, b):
        return tuple((x - y) % p for x, y in zip(a, b))

    def chi(a):
        return 0 if not any(a) else (1 if a in squares else -1)

    return elems, sub, chi


@lru_cache(maxsize=None)
def _jacobsthal(q: int) -> np.ndarray:
    elems, sub, chi = _quadratic_character(q)
    return np.array([[chi(sub(b, a)) for b in elems] for a in elems], dtype=int)


@lru_cache(maxsize=None)
def _conference(m: int) -> Optional[np.ndarray]:
    if m == 2:
        return np.array([[0, 1], [1, 0]])
    if m < 2 or m % 2:
        return None
    q = m - 1
    pk = _prime_power(q)
    if pk is None or pk[1] > 3:
        return None
    Q = _jacobsthal(q)
    ones = np.ones(q, dtype=int)
    sign = 1 if q % 4 == 1 else -1  # symmetric when q = 1 (mod 4), skew when q = 3 (mod 4)
    return np.block([[np.zeros((1, 1), dtype=int), ones[None, :]], [sign * ones[:, None], Q]])


def conference_matrix(m: int) -> Optional[np.ndarray]:
    """A conference matrix of order ``m`` (``C.T @ C == (m - 1) I``, zero diagonal), or None.

    Built for ``m = 2`` and for ``m = q + 1`` with ``q`` an odd prime power ``p``, ``p^2`` or
    ``p^3`` (Paley). Orders such as 16, 22 and 34 are not built.
    """
    C = _conference(int(m))
    return None if C is None else C.copy()


@lru_cache(maxsize=None)
def _hadamard(n: int) -> Optional[np.ndarray]:
    if n == 1:
        return np.ones((1, 1), dtype=int)
    if n == 2:
        return np.array([[1, 1], [1, -1]])
    if n % 4:
        return None
    candidates = []
    q = n - 1  # Paley I
    pk = _prime_power(q)
    if pk and pk[0] != 2 and pk[1] <= 3 and q % 4 == 3:
        C = _conference(n)
        candidates.append(C + np.eye(n, dtype=int))
    q = n // 2 - 1  # Paley II
    pk = _prime_power(q)
    if not candidates and pk and pk[0] != 2 and pk[1] <= 3 and q % 4 == 1:
        C = _conference(n // 2)
        eye = np.eye(n // 2, dtype=int)
        candidates.append(np.block([[C + eye, C - eye], [C - eye, -C - eye]]))
    if not candidates:  # Sylvester doubling
        H = _hadamard(n // 2)
        if H is not None:
            candidates.append(np.block([[H, H], [H, -H]]))
    if not candidates:
        return None
    H = candidates[0]
    return H * H[0][None, :] * H[:, 0][:, None]  # normalize: first row and column all +1


def hadamard(n: int) -> Optional[np.ndarray]:
    """A normalized Hadamard matrix of order ``n`` (``H.T @ H == n I``), or None if not built."""
    H = _hadamard(int(n))
    return None if H is None else H.copy()


# --------------------------------------------------------------------------------------
# Two-level and three-level screening designs
# --------------------------------------------------------------------------------------


def plackett_burman(n_factors: int) -> np.ndarray:
    """Plackett-Burman design: the smallest orthogonal two-level main-effects design built here.

    Uses ``n`` runs, the smallest multiple of four above ``n_factors`` for which a Hadamard
    matrix is built (12 runs for 8 to 11 factors).
    """
    k = _check_factors(n_factors)
    n = 4 * (k // 4 + 1)
    while _hadamard(n) is None:
        n += 4
    return _hadamard(n)[:, 1 : k + 1].astype(float)


def _dsd_order(k: int) -> int:
    m = k + (k % 2)
    m = max(m, 4)
    while _conference(m) is None:
        m += 2
    return m


def definitive_screening(n_factors: int, categorical: Optional[Sequence[bool]] = None) -> np.ndarray:
    """Definitive screening design (Jones and Nachtsheim, 2011; 2013).

    Rows are a conference matrix ``C``, its fold-over ``-C`` and a centre run, so
    ``2m + 1`` runs where ``m`` is the smallest built order with ``m >= n_factors``
    (17 runs for 7 or 8 factors). Main effects are orthogonal to each other and to all
    second-order effects.

    Columns flagged in ``categorical`` are two-level factors, in the spirit of Jones and
    Nachtsheim (2013): their zeros become +1 in both ``C`` and ``-C``, and the centre run is
    replaced by two runs with every categorical factor at +1 and at -1, giving ``2m + 2``
    runs. Continuous main effects stay orthogonal to each other, to the categorical main
    effects, to the intercept and to all continuous second-order effects; each categorical
    column has a cross-product of 2 with the intercept and with the other categorical
    columns (correlation ``1 / (m + 1)``).
    """
    k = _check_factors(n_factors)
    cat = np.zeros(k, dtype=bool) if categorical is None else np.asarray(categorical, dtype=bool)
    if cat.shape != (k,):
        raise ValueError("categorical must have one flag per factor")
    return definitive_screening_from_columns(_conference(_dsd_order(k))[:, :k], cat)


def full_factorial(n_factors: int) -> np.ndarray:
    """Two-level full factorial: ``2**n_factors`` runs."""
    k = _check_factors(n_factors)
    if k > 16:
        raise ValueError("a full factorial with more than 16 factors has over 65536 runs")
    return np.array(list(itertools.product([-1.0, 1.0], repeat=k)))[:, ::-1].copy()


def _no_short_words(masks: list, new: int, max_len: int) -> bool:
    """True if no product of ``new`` with fewer than ``max_len`` other columns is constant."""
    for r in range(0, max_len - 1):
        for combo in itertools.combinations(masks, r):
            acc = new
            for c in combo:
                acc ^= c
            if acc == 0:
                return False
    return True


@lru_cache(maxsize=None)
def _ff_generators(k: int, res: int) -> Optional[tuple]:
    """Masks of the columns of a 2^(k-p) design of resolution >= res, fewest runs first."""
    for base in range(1, k + 1):
        cols = [1 << i for i in range(base)]
        if base == k:
            return tuple(cols)
        candidates = [
            sum(1 << i for i in s)
            for size in range(res - 1, base + 1)
            for s in itertools.combinations(range(base), size)
        ]

        def search(chosen, start):
            if len(chosen) == k:
                return chosen
            for idx in range(start, len(candidates)):
                c = candidates[idx]
                if _no_short_words(chosen, c, res):
                    found = search(chosen + [c], idx + 1)
                    if found:
                        return found
            return None

        found = search(cols, 0)
        if found:
            return tuple(found)
    return None


def fractional_factorial(n_factors: int, resolution: int = 5) -> np.ndarray:
    """Regular two-level fractional factorial of at least the given resolution, fewest runs.

    Resolution V (the default) keeps main effects and two-factor interactions free of each
    other: 16 runs for 5 factors, 32 for 6, 64 for 7 or 8 and 128 for 9 to 11.
    """
    k = _check_factors(n_factors)
    if resolution < 3:
        raise ValueError("resolution must be at least 3")
    masks = _ff_generators(k, int(resolution))
    base = max(masks).bit_length() if k > 1 else 1
    base = max(base, max(m.bit_length() for m in masks))
    F = full_factorial(base)
    cols = [np.prod(F[:, [i for i in range(base) if m >> i & 1]], axis=1) for m in masks]
    return np.column_stack(cols)


def resolution(design: np.ndarray, max_order: int = 8) -> float:
    """Resolution of a two-level design: the length of its shortest constant column product.

    Returns ``inf`` if no product of up to ``max_order`` columns is constant.
    """
    X = np.asarray(design, dtype=float)
    if not np.all(np.isin(X, (-1.0, 1.0))):
        raise ValueError("resolution is defined here for two-level (+/-1) designs")
    for r in range(1, min(max_order, X.shape[1]) + 1):
        for combo in itertools.combinations(range(X.shape[1]), r):
            prod = np.prod(X[:, combo], axis=1)
            if np.all(prod == prod[0]):
                return float(r)
    return float("inf")


# --------------------------------------------------------------------------------------
# Space-filling designs
# --------------------------------------------------------------------------------------


def latin_hypercube(n_runs: int, n_factors: int, seed=None) -> np.ndarray:
    """Latin hypercube sample in coded units."""
    from scipy.stats import qmc

    return 2.0 * qmc.LatinHypercube(_check_factors(n_factors), seed=seed).random(int(n_runs)) - 1.0


def sobol(n_runs: int, n_factors: int, seed=None) -> np.ndarray:
    """Scrambled Sobol' points in coded units (balance is best when ``n_runs`` is a power of 2)."""
    from scipy.stats import qmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the balance warning for n != 2**m
        u = qmc.Sobol(_check_factors(n_factors), scramble=True, seed=seed).random(int(n_runs))
    return 2.0 * u - 1.0


def random_design(n_runs: int, n_factors: int, seed=None) -> np.ndarray:
    """Independent uniform points in coded units."""
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size=(int(n_runs), _check_factors(n_factors)))


# --------------------------------------------------------------------------------------
# By name
# --------------------------------------------------------------------------------------


def _check_factors(n_factors) -> int:
    k = int(n_factors)
    if k != n_factors or k < 1:
        raise ValueError("the number of factors must be a positive integer")
    return k


def _canonical(name: str) -> str:
    key = _ALIASES.get(name, name)
    if key not in DESIGNS:
        raise ValueError(f"unknown design {name!r}; choose one of {DESIGNS}")
    return key


def design_size(name: str, n_factors: int, categorical: Optional[Sequence[bool]] = None) -> int:
    """Number of runs of a structured design, or of a DSD for space-filling designs."""
    key = _canonical(name)
    k = _check_factors(n_factors)
    if key == "pb":
        return len(plackett_burman(k))
    if key == "ff5":
        return len(fractional_factorial(k))
    if key == "full":
        return 2**k
    cat = np.zeros(k, bool) if categorical is None else np.asarray(categorical, bool)
    return 2 * _dsd_order(k) + (2 if cat.any() and key == "dsd" else 1)


def coded_design(
    name: str,
    n_factors: int,
    *,
    n_runs: Optional[int] = None,
    categorical: Optional[Sequence[bool]] = None,
    seed=None,
    randomize: bool = True,
) -> np.ndarray:
    """A design by name, in coded units.

    Args:
        name: one of :data:`DESIGNS` (``"dsd"``, ``"pb"``, ``"ff5"``, ``"full"``, ``"lhs"``,
            ``"sobol"``, ``"random"``) or a long name such as ``"definitive_screening"``.
        n_factors: number of factors.
        n_runs: runs of a space-filling design; defaults to the size of a DSD for the same
            factors. Not used by structured designs.
        categorical: flags of two-level categorical factors (used by the DSD).
        seed: seed or ``numpy.random.Generator``.
        randomize: for structured designs, pick the columns at random from those the
            construction offers, flip column signs at random and shuffle the run order.
            Space-filling designs are always random.
    """
    key = _canonical(name)
    k = _check_factors(n_factors)
    rng = np.random.default_rng(seed)
    cat = np.zeros(k, bool) if categorical is None else np.asarray(categorical, bool)
    if key in _STRUCTURED:
        if key == "dsd":
            m = _dsd_order(k)
            cols = rng.choice(m, size=k, replace=False) if randomize else np.arange(k)
            X = definitive_screening_from_columns(_conference(m)[:, cols], cat)
        elif key == "pb":
            if randomize:
                n = len(plackett_burman(k))
                H = _hadamard(n)[:, 1:]
                X = H[:, rng.choice(n - 1, size=k, replace=False)].astype(float)
            else:
                X = plackett_burman(k)
        elif key == "ff5":
            X = fractional_factorial(k)
            if randomize:
                X = X[:, rng.permutation(k)]
        else:
            X = full_factorial(k)
        if randomize:
            X = X * rng.choice([-1.0, 1.0], size=k)
            X = X[rng.permutation(len(X))]
        return X
    n = design_size("dsd", k, cat) if n_runs is None else int(n_runs)
    if n < 1:
        raise ValueError("n_runs must be positive")
    if key == "lhs":
        return latin_hypercube(n, k, seed=rng)
    if key == "sobol":
        return sobol(n, k, seed=rng)
    return random_design(n, k, seed=rng)


def definitive_screening_from_columns(C: np.ndarray, categorical: np.ndarray) -> np.ndarray:
    """A DSD from chosen conference-matrix columns (see :func:`definitive_screening`)."""
    C = np.asarray(C, dtype=float)
    k = C.shape[1]
    cat = np.asarray(categorical, dtype=bool)
    top, bottom = C.copy(), -C
    if cat.any():
        top[:, cat] = np.where(top[:, cat] == 0, 1.0, top[:, cat])
        bottom[:, cat] = np.where(bottom[:, cat] == 0, 1.0, bottom[:, cat])
        centre = np.zeros((2, k))
        centre[0, cat], centre[1, cat] = 1.0, -1.0
    else:
        centre = np.zeros((1, k))
    return np.vstack([top, bottom, centre])


def shrink_coded(X: np.ndarray, shrink: float, categorical: Optional[Sequence[bool]] = None) -> np.ndarray:
    """Pull the numeric columns of a coded design toward the centre by the factor ``shrink``."""
    if not 0.0 < shrink <= 1.0:
        raise ValueError("shrink must be in (0, 1]")
    X = np.array(X, dtype=float, copy=True)
    cat = np.zeros(X.shape[1], bool) if categorical is None else np.asarray(categorical, bool)
    X[:, ~cat] *= shrink
    return X


def design_table(
    space,
    design: str = "dsd",
    *,
    shrink: float = 1.0,
    n_runs: Optional[int] = None,
    seed=None,
    randomize: bool = False,
):
    """A design as configurations of a search space.

    Returns a ``pandas.DataFrame`` with a ``run`` column if pandas is installed, otherwise a
    list of dicts. Use it to run a design by hand or in another tool.

    Example::

        design_table({"lr": (1e-4, 0.5, "log"), "layers": (1, 4), "act": ["relu", "tanh"]})
    """
    space = as_space(space)
    cat = space.categorical_mask
    X = coded_design(design, space.dim, n_runs=n_runs, categorical=cat, seed=seed, randomize=randomize)
    X = shrink_coded(X, shrink, cat)
    configs = space.decode(space.coded_to_unit(X))
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is optional
        return configs
    frame = pd.DataFrame(configs, columns=space.names)
    frame.insert(0, "run", np.arange(1, len(frame) + 1))
    return frame

