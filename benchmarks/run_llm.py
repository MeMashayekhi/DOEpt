"""Tuning the LoRA settings of language models with 30 training runs, on emulators.

    python benchmarks/run_llm.py [--tasks qwen3-8b qwen3-4b] [--seeds 200]

The proposed method, a definitive screening design followed by Bayesian optimization
(``dsd+bo``), is compared with random search, TPE, BoTorch and the same optimizer started
from other points. For a given seed all methods see the same noise. Results:
output/llm/results.jsonl. Needs ``botorch`` for the method of that name.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import default_workers, run_tasks, single_threaded, write_config  # noqa: E402

single_threaded()

import numpy as np  # noqa: E402
from llm_tasks import TASKS, get_task  # noqa: E402
from methods import random_search, tpe  # noqa: E402

from doept import Optimizer  # noqa: E402
from doept.designs import coded_design, design_size  # noqa: E402

BUDGET = 30
#: name -> (starting points, their number; None: as many as the DSD), continued with doept's BO
STARTS = {
    "dsd+bo": ("dsd", None),
    "lhs+bo": ("lhs", None),
    "sobol+bo": ("sobol", None),
    "random+bo": ("random", None),
    "lhs10+bo": ("lhs", 10),
    "lhs6+bo": ("lhs", 6),
    "shuffled+bo": ("dsd", None),  # the levels of the DSD in random order: its structure is lost
}
METHODS = (*STARTS, "botorch", "tpe", "random")

task_of = lru_cache(maxsize=None)(get_task)


def run_start(name, space, evaluate, seed):
    design, n = STARTS[name]
    cat = space.categorical_mask
    n = None if design == "dsd" else n or design_size("dsd", space.dim, cat)
    opt = Optimizer(space, BUDGET, design=design, n_init=n, seed=seed)
    if name == "shuffled+bo":
        X = coded_design("dsd", space.dim, categorical=cat, seed=np.random.default_rng(seed), randomize=True)
        rng = np.random.default_rng([seed, 2])
        U = space.snap(space.coded_to_unit(np.column_stack([rng.permutation(c) for c in X.T])))
        _, first = np.unique(np.round(U, 9), axis=0, return_index=True)
        opt._queue = list(U[np.sort(first)])
        opt._seen = {tuple(np.round(u, 9)) for u in opt._queue}
    while not opt.done:
        c = opt.ask()
        opt.tell(c, evaluate(c))


def run_botorch(space, evaluate, budget, seed, n_init=10):
    """BoTorch's default Gaussian process and log expected improvement after ``n_init`` Sobol' points."""
    import warnings

    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf, optimize_acqf_mixed
    from gpytorch.mlls import ExactMarginalLogLikelihood

    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    U = space.snap(space.coded_to_unit(coded_design("sobol", space.dim, n_runs=n_init, seed=np.random.default_rng(seed))))
    y = [evaluate(space.decode(u)) for u in U]
    width = space.features(U).shape[1]
    onehot = [j for j in range(width) if j not in space.numeric_columns]
    if onehot and space.categorical_mask.sum() != 1:
        raise NotImplementedError("one categorical parameter at most")
    bounds = torch.stack([torch.zeros(width), torch.ones(width)]).double()
    while len(y) < budget:
        X = torch.tensor(space.features(U))
        Y = -torch.tensor(y).double()[:, None]
        model = SingleTaskGP(X, Y)  # standardizes the values itself
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acq = LogExpectedImprovement(model, best_f=Y.max())
        kw = dict(acq_function=acq, bounds=bounds, q=1, num_restarts=5, raw_samples=256)
        if onehot:
            fixed = [{j: float(j == k) for j in onehot} for k in onehot]
            x, _ = optimize_acqf_mixed(fixed_features_list=fixed, **kw)
        else:
            x, _ = optimize_acqf(**kw)
        x = x[0].numpy()
        u = np.empty(space.dim)
        u[~space.categorical_mask] = x[space.numeric_columns]
        if onehot:
            u[space.categorical_mask] = (np.argmax(x[onehot]) + 0.5) / len(onehot)
        u = space.snap(u)
        U = np.vstack([U, u])
        y.append(evaluate(space.decode(u)))


def worker(t) -> list:
    task = task_of(t["task"], t["typical_noise"])
    eps = np.random.default_rng([t["seed"], 7]).normal(0.0, task.noise, BUDGET)
    true, seen = [], []

    def evaluate(config):
        true.append(task(config))
        seen.append(true[-1] + eps[len(true) - 1])
        return seen[-1]

    start = time.process_time()
    if t["method"] in STARTS:
        run_start(t["method"], task.space, evaluate, t["seed"])
    else:
        run = {"botorch": run_botorch, "tpe": tpe, "random": random_search}[t["method"]]
        run(task.space, evaluate, BUDGET, t["seed"])
    assert len(true) == BUDGET
    return [dict(task=t["task"], method=t["method"], seed=t["seed"], true=true, seen=seen,
                 cpu_seconds=time.process_time() - start)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/llm"))
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--typical-noise", action="store_true", help="sensitivity check: median instead of pooled noise; use another --out")
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args()
    for t in a.tasks:
        get_task(t)  # downloads what is missing
    write_config(a.out, vars(a))
    tasks = [dict(task_id=f"{t}|{m}|{s}", task=t, method=m, seed=s, typical_noise=a.typical_noise) for s in range(1000, 1000 + a.seeds) for t in a.tasks for m in a.methods]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
