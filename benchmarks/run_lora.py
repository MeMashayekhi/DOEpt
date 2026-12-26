"""Paper 2: tuning the LoRA settings of a small language model with 30 training runs.

Compares TPE with BO started from a Latin hypercube of 10 runs.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import N_TEST, N_TRAIN, N_VAL, SPACE, TASKS, evaluate, load_task  # noqa: E402
from runner import clean, run_tasks, write_config  # noqa: E402

from doept import Optimizer  # noqa: E402

METHODS = ("tpe", "lhs+bo")
TEST_TASKS = ("emotion", "ag_news")  # banking77 was used to try out ideas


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


def run_bo(objective, budget, n_init, seed):
    opt = Optimizer(SPACE, budget, design="lhs", n_init=n_init, seed=seed)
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

    run = run_tpe if task["method"] == "tpe" else run_bo
    run(objective, task["budget"], task["n_init"], seed=4000 + task["instance"])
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
    write_config(a.out, vars(a) | {"sizes": sizes})
    tasks = [dict(task_id=f"{t}|{i}|{m}", task=t, instance=i, method=m, budget=a.budget, n_init=a.n_init,
                  cache=str(a.out / "evaluations.jsonl"), sizes=sizes)
             for i in range(a.instances) for t in a.tasks for m in a.methods]
    (a.out / "evaluations.jsonl").touch()
    run_tasks(tasks, worker, a.out / "results.jsonl", workers=1)  # one at a time: they share the GPU


if __name__ == "__main__":
    main()
