"""Seconds that Bayesian optimization needs to propose one run, on one core.

    uv run --group bench python benchmarks/time_bo.py
"""

from runner import single_threaded

single_threaded()

import time  # noqa: E402

import numpy as np  # noqa: E402

from doept import Space  # noqa: E402
from doept._surrogate import N_MODELS, propose  # noqa: E402

REPEATS = 5


def seconds(d: int, n: int, n_models: int) -> float:
    """Median time of a proposal after ``n`` runs with ``d`` parameters."""
    space, times = Space({f"x{i}": (0.0, 1.0) for i in range(d)}), []
    for r in range(REPEATS):
        rng = np.random.default_rng(r)
        X = rng.random((n, d))
        y = np.sum((X - 0.4) ** 2, axis=1)
        start = time.perf_counter()
        propose(X, y, space, set(), rng, n_models)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main():
    print(f"parameters  runs  one fit (s)  {N_MODELS} averaged (s)")
    for d in (4, 8, 12):
        for n in (10, 30, 100, 200):
            print(f"{d:10d}  {n:4d}  {seconds(d, n, 0):11.3f}  {seconds(d, n, N_MODELS):15.3f}")


if __name__ == "__main__":
    main()
