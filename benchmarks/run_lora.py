"""Paper 2: does knowing how LoRA settings combine help to tune them?

The learning rate, the adapter scale and the rank all multiply the size of the weight update,
so a change in one can be made up by another. A Gaussian process on the raw settings has to
find this out from a few dozen training runs. Here it is told: the learning rate coordinate is
replaced by a combined one, and the first runs are spread evenly along it.

=============  =========================================  ======================================
method         first 10 runs                              surrogate's learning rate coordinate
=============  =========================================  ======================================
tpe            Optuna's default start                     (no Gaussian process)
lhs+bo         Latin hypercube                            learning rate
lhs+prod       the same Latin hypercube                   learning rate x scale (simple control)
sym+bo         Latin hypercube, even along the            learning rate x scale x rank
               combined coordinate
=============  =========================================  ======================================

The combinations were chosen on banking77 (24 random configurations), which is therefore not
among the default tasks.

    PYTHONPATH=src .venv-vllm/bin/python benchmarks/run_lora.py [--quick]

Results: output/lora/results.jsonl (one row per method, task and instance), and
evaluations.jsonl with every training run, which is reused if the study is restarted or if
two methods ask for the same configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import N_TEST, N_TRAIN, N_VAL, SPACE, TASKS, evaluate, load_task  # noqa: E402
from runner import clean, run_tasks, write_config  # noqa: E402

from doept import Optimizer, Space  # noqa: E402
from doept.designs import coded_design  # noqa: E402

METHODS = ("tpe", "lhs+bo", "lhs+prod", "sym+bo")
#: settings whose logarithm is added to that of the learning rate, for the surrogate
COMBINED = {"lhs+bo": (), "lhs+prod": ("scale",), "sym+bo": ("scale", "rank")}
TEST_TASKS = ("emotion", "ag_news")
N_CANDIDATES = 1000  # Latin hypercubes that sym+bo chooses from


class CombinedSpace(Space):
    """``SPACE`` whose model inputs have log(learning rate x ``others``) for the learning rate.

    The coordinate keeps the units of the learning rate's own one: a factor on any of the
    settings moves it as far as the same factor on the learning rate.
    """

    def __init__(self, others):
        super().__init__(SPACE)
        self.others = others

    def combined(self, u):
        width = {p.name: np.log(p.high / p.low) for p in self.params if p.log}
        lr = self.names.index("learning_rate")
        return u[..., lr] + sum(u[..., self.names.index(n)] * width[n] / width["learning_rate"] for n in self.others)

    def features(self, u):
        X = super().features(u)  # one column per setting: none is categorical
        X[:, self.names.index("learning_rate")] = self.combined(np.atleast_2d(u))
        return X


class Cache:
    """Finished training runs, keyed by task, instance and configuration."""

    def __init__(self, path: Path, sizes):
        self.path, self.sizes, self.rows = path, sizes, {}
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.rows[r["key"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut short by an interrupted run

    def __call__(self, config, task, instance):
        key = json.dumps([task, instance, {k: config[k] for k in sorted(config)}])
        if key not in self.rows:
            r = clean(dict(key=key, task=task, instance=instance, config=config, **evaluate(config, task, instance, self.sizes)))
            with open(self.path, "a") as f:
                f.write(("" if self.path.stat().st_size == 0 else "\n") + json.dumps(r))
            self.rows[key] = r
        return self.rows[key]


def initial_design(space: CombinedSpace, method: str, n: int, seed: int) -> np.ndarray:
    """First runs in unit-cube coordinates. ``sym+bo`` takes, out of many Latin hypercubes, the
    one that comes closest to being one along the combined coordinate too: its runs are placed
    nearest to the middles of ``n`` equally likely intervals."""
    rng = np.random.default_rng([22, seed])
    if method != "sym+bo":
        return space.snap((coded_design("lhs", space.dim, n_runs=n, seed=rng) + 1) / 2)
    reference = np.sort(space.combined(np.random.default_rng(0).random((100_000, space.dim))))
    designs = [space.snap((coded_design("lhs", space.dim, n_runs=n, seed=rng) + 1) / 2) for _ in range(N_CANDIDATES)]
    middles = (np.arange(n) + 0.5) / n

    def unevenness(U):
        return np.sum((np.searchsorted(reference, np.sort(space.combined(U))) / len(reference) - middles) ** 2)

    return min(designs, key=unevenness)


def run_bo(method, objective, budget, n_init, seed):
    # an Optimizer whose initial design is replaced by ours
    space = CombinedSpace(COMBINED[method])
    opt = Optimizer(space, budget, design="random", n_init=n_init, strategy="bo", seed=seed)
    U = initial_design(space, method, n_init, seed)
    opt._queue, opt._seen = list(U), {tuple(np.round(u, 9)) for u in U}
    while not opt.done:
        c = opt.ask()
        opt.tell(c, objective(c))


def run_tpe(objective, budget, n_init, seed):
    import optuna
    from optuna.distributions import FloatDistribution, IntDistribution

    from doept import Integer

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    dists = {p.name: (IntDistribution if isinstance(p, Integer) else FloatDistribution)(p.low, p.high, log=p.log)
             for p in SPACE.params}
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_init))
    for _ in range(budget):
        trial = study.ask(dists)
        v = objective(dict(trial.params))
        if math.isfinite(v):
            study.tell(trial, v)
        else:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)


CACHES: dict = {}


def worker(task) -> list:
    cache = CACHES.setdefault(task["cache"], Cache(Path(task["cache"]), task["sizes"]))
    trace = []

    def objective(c):
        r = cache(c, task["task"], task["instance"])
        trace.append(r)
        v = r["val_nll"]
        print(f"    {task['task_id']} {len(trace)}/{task['budget']}: nll {v if v is None else round(v, 3)}, "
              f"error {r['val_error']:.3f}, {r['seconds']:.0f}s", flush=True)
        return float("nan") if v is None else v

    args = (objective, task["budget"], task["n_init"], 4000 + task["instance"])
    run_tpe(*args) if task["method"] == "tpe" else run_bo(task["method"], *args)
    keys = ("val_nll", "val_error", "test_nll", "test_error", "seconds")
    return [dict(task=task["task"], instance=task["instance"], method=task["method"], budget=task["budget"],
                 n_init=task["n_init"], chance_error=trace[0]["chance_error"], configs=[r["config"] for r in trace],
                 **{k: [r[k] for r in trace] for k in keys})]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/lora"))
    p.add_argument("--tasks", nargs="+", default=list(TEST_TASKS), choices=list(TASKS))
    p.add_argument("--instances", type=int, default=5)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--budget", type=int, default=30)
    p.add_argument("--n-init", type=int, default=10)
    p.add_argument("--quick", action="store_true", help="smoke test: 1 instance, 4 tiny runs per method")
    p.add_argument("--download", action="store_true", help="only download the datasets and the model")
    a = p.parse_args()
    sizes = (N_TRAIN, N_VAL, N_TEST)
    if a.quick:
        sizes = (64, 50, 50)
        a.tasks, a.instances, a.budget, a.n_init = a.tasks[:1], 1, 4, 3
        a.out = a.out.with_name(a.out.name + "_quick")
    for t in a.tasks:
        load_task(t, 0)
    if a.download:
        return
    write_config(a.out, vars(a) | {"combined": COMBINED, "sizes": sizes})
    tasks = [dict(task_id=f"{t}|{i}|{m}", task=t, instance=i, method=m, budget=a.budget, n_init=a.n_init,
                  cache=str(a.out / "evaluations.jsonl"), sizes=sizes)
             for i in range(a.instances) for t in a.tasks for m in a.methods]
    (a.out / "evaluations.jsonl").touch()
    run_tasks(tasks, worker, a.out / "results.jsonl", workers=1)  # one at a time: they share the GPU


if __name__ == "__main__":
    main()
