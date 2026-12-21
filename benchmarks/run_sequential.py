"""Study 2: initial design x continuation strategy on synthetic problems, at equal budgets.

Every method gets ``n0 + 4 d`` evaluations, where ``n0`` is the size of the DSD for the
problem's space. Baselines: random search, Sobol' points and Optuna's TPE.

    uv run --group bench python benchmarks/run_sequential.py            # full study
    uv run --group bench python benchmarks/run_sequential.py --quick    # smoke test

Results: output/sequential/results.jsonl (one row per run, with every value in order).
"""

from runner import single_threaded

single_threaded()

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from methods import METHODS, n_init, run  # noqa: E402
from problems import LOCATIONS, SYNTHETIC, synthetic  # noqa: E402
from runner import default_workers, run_tasks, write_config  # noqa: E402


def budget(space) -> int:
    return n_init(space) + 4 * sum(1 for m in space.categorical_mask if not m)


def worker(task):
    prob = synthetic(task["problem"], task["dim"], task["instance"], task["location"])
    B = budget(prob.space)
    start = time.time()
    _, values = run(task["method"], prob.space, prob.evaluate, B, seed=1000 + task["instance"])
    return [
        dict(
            problem=task["problem"], dim=task["dim"], location=task["location"], instance=task["instance"],
            method=task["method"], budget=B, n_init=n_init(prob.space), values=values,
            seconds=time.time() - start,
        )
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/sequential"))
    p.add_argument("--problems", nargs="+", default=list(SYNTHETIC))
    p.add_argument("--dims", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--locations", nargs="+", default=list(LOCATIONS))
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--quick", action="store_true", help="2 problems, dimension 4, 2 instances")
    a = p.parse_args()
    if a.quick:
        a.problems, a.dims, a.instances = ["sphere", "mixed"], [4], 2
        a.out = a.out.with_name(a.out.name + "_quick")
    write_config(a.out, vars(a))
    tasks = [
        dict(task_id=f"{pr}|{d}|{loc}|{i}|{m}", problem=pr, dim=d, location=loc, instance=i, method=m)
        for d in sorted(a.dims, reverse=True)  # slow tasks first, for better load balance
        for pr in a.problems
        for loc in a.locations
        for i in range(a.instances)
        for m in a.methods
    ]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
