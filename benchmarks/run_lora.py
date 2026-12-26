"""Paper 2: where should the first fine-tuning runs of a language model go?

Tunes eight LoRA settings of a small language model with 30 training runs, 10 of them in the
initial design. The methods differ in where those first runs are and in whether they know the
usual default settings:

=============  ==========================================================  ==============
method         first 10 runs                                               knows defaults
=============  ==========================================================  ==============
random         uniform (and all later runs)                                no
tpe            Optuna's default start                                      no
lhs+bo         Latin hypercube over the full ranges                        no
lhs-s+bo       Latin hypercube shrunk to 0.6 toward the middle             no
tpe+def        the default, then as tpe                                    yes
lhs+def+bo     the default, then a Latin hypercube over the full ranges    yes
lhs-d+bo       the default, then a Latin hypercube shrunk toward it        yes
=============  ==========================================================  ==============

    PYTHONPATH=src .venv-vllm/bin/python benchmarks/run_lora.py [--pilot | --quick]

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
from finetune import DEFAULT, N_TEST, N_TRAIN, N_VAL, SPACE, TASKS, evaluate, load_task  # noqa: E402
from runner import clean, run_tasks, write_config  # noqa: E402

from doept import Optimizer  # noqa: E402
from doept.designs import coded_design  # noqa: E402

METHODS = ("random", "tpe", "lhs+bo", "lhs-s+bo", "tpe+def", "lhs+def+bo", "lhs-d+bo")
SHRINK = 0.6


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


def initial_design(method: str, n: int, seed: int) -> np.ndarray:
    """First runs in unit-cube coordinates. The Latin hypercube methods of an instance share
    their base design, so differences come from where it is put."""
    default = SPACE.encode(DEFAULT)
    if method in ("lhs+bo", "lhs-s+bo"):
        U = (coded_design("lhs", SPACE.dim, n_runs=n, seed=np.random.default_rng([22, seed])) + 1) / 2
        return SPACE.snap(0.5 + SHRINK * (U - 0.5) if method == "lhs-s+bo" else U)
    U = (coded_design("lhs", SPACE.dim, n_runs=n - 1, seed=np.random.default_rng([23, seed])) + 1) / 2
    if method == "lhs-d+bo":
        U = default + SHRINK * (U - default)
    return SPACE.snap(np.vstack([default, U]))


def run_bo(method, objective, budget, n_init, seed):
    # an Optimizer whose initial design is replaced by ours
    opt = Optimizer(SPACE, budget, design="random", n_init=n_init, strategy="bo", seed=seed)
    if method != "random":
        U = initial_design(method, n_init, seed)
        opt._queue, opt._seen = list(U), {tuple(np.round(u, 9)) for u in U}
    else:
        opt = Optimizer(SPACE, budget, design="random", n_init=budget, strategy="none", seed=seed)
    while not opt.done:
        c = opt.ask()
        opt.tell(c, objective(c))


def run_tpe(method, objective, budget, n_init, seed):
    import optuna
    from optuna.distributions import FloatDistribution, IntDistribution

    from doept import Integer

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    dists = {p.name: (IntDistribution if isinstance(p, Integer) else FloatDistribution)(p.low, p.high, log=p.log)
             for p in SPACE.params}
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_init))
    if method == "tpe+def":
        study.enqueue_trial(DEFAULT)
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

    fn = run_tpe if task["method"].startswith("tpe") else run_bo
    fn(task["method"], objective, task["budget"], task["n_init"], seed=4000 + task["instance"])
    keys = ("val_nll", "val_error", "test_nll", "test_error", "seconds")
    return [dict(task=task["task"], instance=task["instance"], method=task["method"], budget=task["budget"],
                 n_init=task["n_init"], chance_error=trace[0]["chance_error"], configs=[r["config"] for r in trace],
                 **{k: [r[k] for r in trace] for k in keys})]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/lora"))
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--instances", type=int, default=5)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--budget", type=int, default=30)
    p.add_argument("--n-init", type=int, default=10)
    p.add_argument("--pilot", action="store_true", help="first task, 3 instances; the full study reuses its runs")
    p.add_argument("--quick", action="store_true", help="smoke test: 1 instance, 4 tiny runs per method")
    p.add_argument("--download", action="store_true", help="only download the datasets and the model")
    a = p.parse_args()
    if a.pilot:
        a.tasks, a.instances = a.tasks[:1], 3
    sizes = (N_TRAIN, N_VAL, N_TEST)
    if a.quick:
        sizes = (64, 50, 50)
        a.tasks, a.instances, a.budget, a.n_init = a.tasks[:1], 1, 4, 3
        a.out = a.out.with_name(a.out.name + "_quick")
    for t in a.tasks:
        load_task(t, 0)
    if a.download:
        return
    write_config(a.out, vars(a) | {"default": DEFAULT, "shrink": SHRINK, "sizes": sizes})
    tasks = [dict(task_id=f"{t}|{i}|{m}", task=t, instance=i, method=m, budget=a.budget, n_init=a.n_init,
                  cache=str(a.out / "evaluations.jsonl"), sizes=sizes)
             for i in range(a.instances) for t in a.tasks for m in a.methods]
    (a.out / "evaluations.jsonl").touch()
    run_tasks(tasks, worker, a.out / "results.jsonl", workers=1)  # one at a time: they share the GPU


if __name__ == "__main__":
    main()
