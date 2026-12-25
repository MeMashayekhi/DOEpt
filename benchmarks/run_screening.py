"""Study 4, simulation: which few of 8 parameters matter, from 17 runs?

Compares designs (DSD at full range and shrunk, Latin hypercube at full range and shrunk,
random) and ways of ranking the parameters (main effects, Optuna's fANOVA and PED-ANOVA) on
problems where 3 of the 8 parameters matter.

    uv run --group bench python benchmarks/run_screening.py            # full study
    uv run --group bench python benchmarks/run_screening.py --quick    # smoke test

Results: output/screening/results.jsonl (one row per design, ranking and instance).
"""

from runner import single_threaded

single_threaded()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from runner import default_workers, run_tasks, write_config  # noqa: E402
from screening import RANKERS, screening_problem, top_k  # noqa: E402

from doept.designs import coded_design, design_size, shrink_coded  # noqa: E402

DESIGNS = {"dsd": ("dsd", 1.0), "dsd-s": ("dsd", 0.6), "lhs": ("lhs", 1.0), "lhs-s": ("lhs", 0.6),
           "random": ("random", 1.0)}
DIM, ACTIVE = 8, 3


def worker(task):
    rows = []
    n, cat = design_size("dsd", DIM), np.zeros(DIM, bool)
    for i in range(*task["instances"]):
        for name, (design, shrink) in DESIGNS.items():
            # the same problem and noise stream for every design
            rng = np.random.default_rng([5, i, int(1000 * task["noise"]), len(task["kind"])])
            f, active = screening_problem(task["kind"], DIM, ACTIVE, rng, task["noise"])
            X = coded_design(design, DIM, n_runs=n, seed=np.random.default_rng([6, i]))
            U = (shrink_coded(X, shrink) + 1.0) / 2.0
            y = f(U)
            for rank, fn in RANKERS.items():
                hit = len(top_k(fn(U, y, cat), ACTIVE, np.random.default_rng([7, i])) & active)
                rows.append(dict(kind=task["kind"], noise=task["noise"], instance=i, design=name, ranking=rank,
                                 n=n, found=hit / ACTIVE))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/screening"))
    p.add_argument("--instances", type=int, default=200)
    p.add_argument("--noises", nargs="+", type=float, default=[0.1, 0.5])
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--quick", action="store_true", help="4 instances")
    a = p.parse_args()
    if a.quick:
        a.instances = 4
        a.out = a.out.with_name(a.out.name + "_quick")
    write_config(a.out, vars(a))
    step = 10
    tasks = [dict(task_id=f"{k}|{s}|{i}", kind=k, noise=s, instances=(i, min(i + step, a.instances)))
             for k in ("monotone", "interior") for s in a.noises for i in range(0, a.instances, step)]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
