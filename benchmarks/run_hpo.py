"""Study 3: tuning a multilayer perceptron (8 mixed hyperparameters) on four datasets.

Every method gets the same budget of cross-validated evaluations. For the configuration
each method picks, after its initial design and at the end, the held-out test error is
also recorded, so the one-shot (ARCH-style) result can be compared with the full run.

    uv run --group bench python benchmarks/run_hpo.py            # full study
    uv run --group bench python benchmarks/run_hpo.py --quick    # smoke test

Results: output/hpo/results.jsonl (one row per run).
"""

from runner import single_threaded

single_threaded()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from methods import METHODS, n_init, run  # noqa: E402
from problems import HPO_DATASETS, MLP_SPACE, hpo  # noqa: E402
from runner import default_workers, run_tasks, write_config  # noqa: E402

DEFAULT_METHODS = ["random", "sobol", "tpe", "lhs+bo", "lhs-s+bo", "dsd+bo", "dsd-s+bo", "dsd+zoom", "dsd-s+zoom"]


def _best(configs, values):
    finite = [(v, i) for i, v in enumerate(values) if v is not None and math.isfinite(v)]
    if not finite:
        return None, float("nan")
    v, i = min(finite)
    return configs[i], v


def worker(task):
    prob = hpo(task["dataset"], task["instance"], max_iter=task["max_iter"])
    start = time.time()
    configs, values = run(task["method"], prob.space, prob.evaluate, task["budget"], seed=2000 + task["instance"])
    seconds = time.time() - start
    n0 = n_init(prob.space)
    c0, v0 = _best(configs[:n0], values[:n0])
    c1, v1 = _best(configs, values)
    return [
        dict(
            dataset=task["dataset"], instance=task["instance"], method=task["method"], budget=task["budget"],
            n_init=n0, values=values, seconds=seconds,
            best_cv_init=v0, test_error_init=prob.test_error(c0) if c0 else None, config_init=c0,
            best_cv=v1, test_error=prob.test_error(c1) if c1 else None, config=c1,
        )
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/hpo"))
    p.add_argument("--datasets", nargs="+", default=list(HPO_DATASETS))
    p.add_argument("--instances", type=int, default=10)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--max-iter", type=int, default=30, help="training epochs of each MLP")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(METHODS))
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--quick", action="store_true", help="wine only, 2 instances, budget 22, 5 epochs")
    a = p.parse_args()
    if a.quick:
        a.datasets, a.instances, a.budget, a.max_iter = ["wine"], 2, 22, 5
        a.out = a.out.with_name(a.out.name + "_quick")
    if a.budget < n_init(MLP_SPACE):
        p.error(f"budget must be at least the DSD size, {n_init(MLP_SPACE)}")
    write_config(a.out, vars(a))
    tasks = [
        dict(task_id=f"{ds}|{i}|{m}", dataset=ds, instance=i, method=m, budget=a.budget, max_iter=a.max_iter)
        for ds in a.datasets
        for i in range(a.instances)
        for m in a.methods
    ]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
