"""Study 4, many repeats on emulators of the vLLM measurements (needs run_vllm.py first).

* ``screen``: every design and ranking picks the ``K`` most important settings from the DSD's
  number of runs; scored against the reference importances.
* ``tune``: 40 evaluations, either all on tuning the eight settings, or a DSD to choose
  ``K`` settings followed by Bayesian optimization of those only.

    uv run --group bench python benchmarks/run_vllm_emulated.py [--quick]

Results: output/vllm_emulated/results.jsonl.
"""

from runner import single_threaded

single_threaded()

import argparse  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from emulator import RESPONSES, Emulator, K, sobol_indices  # noqa: E402
from methods import run as run_method  # noqa: E402
from run_screening import DESIGNS  # noqa: E402
from runner import default_workers, load_rows, run_tasks, write_config  # noqa: E402
from screening import RANKERS, top_k  # noqa: E402
from serving import SPACE  # noqa: E402

from doept import Optimizer, Space  # noqa: E402
from doept.designs import coded_design, design_size, shrink_coded  # noqa: E402

CAT = SPACE.categorical_mask
N0 = design_size("dsd", SPACE.dim, CAT)
TUNERS = ("random", "tpe", "lhs-s+bo", "dsd-s+bo", "screen+bo", "guess+bo")


def measurements(path):
    df = load_rows(Path(path)).drop_duplicates("task_id")
    ok = df[df.error.isna()].copy()
    for r in RESPONSES:
        ok[r] = [np.log(x[0][r]) for x in ok.runs]
    return df, ok


def encode(configs) -> np.ndarray:
    return SPACE.snap(np.array([SPACE.encode(c) for c in configs]))


@lru_cache(maxsize=None)
def setup(path, response, kind):
    _, ok = measurements(path)
    ref, centre = ok[ok.kind == "reference"], ok[ok.kind == "centre"]
    em = Emulator(SPACE, encode(ref.config), ref[response].to_numpy(), kind)
    _, total = sobol_indices(em, SPACE.dim)
    cand = SPACE.snap(np.random.default_rng(0).random((20_000, SPACE.dim)))
    return em, total, float(centre[response].std(ddof=1)), float(em(cand).min())


def design_points(name, seed):
    design, shrink = DESIGNS[name]
    X = coded_design(design, SPACE.dim, n_runs=N0, categorical=CAT, seed=np.random.default_rng(seed))
    return SPACE.snap(SPACE.coded_to_unit(shrink_coded(X, shrink, CAT)))


def screen(task, em, total, sd):
    truth, rows = top_k(total, K, np.random.default_rng(0)), []
    for i in range(*task["instances"]):
        for name in DESIGNS:
            U = design_points(name, [8, i])
            y = em(U) + np.random.default_rng([9, i]).normal(0.0, sd, len(U))
            for rank, fn in RANKERS.items():
                picked = top_k(fn(U, y, CAT), K, np.random.default_rng([10, i]))
                rows.append(dict(part="screen", instance=i, method=name, ranking=rank,
                                 found=len(picked & truth) / K, captured=float(total[list(picked)].sum() / total.sum())))
    return rows


def tune(task, em, total, sd, best):
    rows = []
    for i in range(*task["instances"]):
        for name in TUNERS:
            rng = np.random.default_rng([11, i])

            def evaluate(c):
                return float(em(SPACE.encode(c)[None])[0] + rng.normal(0.0, sd))

            if name in ("screen+bo", "guess+bo"):
                U = design_points("dsd", [12, i])
                configs = [SPACE.decode(u) for u in U]
                values = [evaluate(c) for c in configs]
                scores = RANKERS["main"](U, np.array(values), CAT) if name == "screen+bo" else rng.random(SPACE.dim)
                keep = sorted(top_k(scores, K, rng))
                fixed = configs[int(np.argmin(values))]  # the other settings stay at the best design run
                sub = Optimizer(Space([SPACE.params[j] for j in keep]), task["budget"] - len(configs),
                                design="lhs", n_init=2 * K + 1, shrink=0.6, seed=i)
                while not sub.done:
                    s = sub.ask()
                    c = fixed | s
                    v = evaluate(c)
                    sub.tell(s, v)
                    configs.append(c)
                    values.append(v)
            else:
                configs, values = run_method(name, SPACE, evaluate, task["budget"], seed=3000 + i)
            true = em(encode(configs))
            pick = [int(np.argmin(values[:t])) for t in range(1, len(values) + 1)]
            rows.append(dict(part="tune", instance=i, method=name, regret=[float(true[p] - best) for p in pick],
                             config=configs[pick[-1]]))
    return rows


def worker(task):
    em, total, sd, best = setup(task["path"], task["response"], task["kind"])
    rows = screen(task, em, total, sd) if task["part"] == "screen" else tune(task, em, total, sd, best)
    return [dict(response=task["response"], emulator=task["kind"], **r) for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("output/vllm/results.jsonl"))
    p.add_argument("--out", type=Path, default=Path("output/vllm_emulated"))
    p.add_argument("--screens", type=int, default=200)
    p.add_argument("--tunes", type=int, default=40)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.screens, a.tunes = 4, 1
        a.out = a.out.with_name(a.out.name + "_quick")
    write_config(a.out, vars(a))
    tasks = []
    for r in RESPONSES:
        for kind in ("gp", "trees"):
            for part, n, step in (("screen", a.screens, 20), ("tune", a.tunes, 2)):
                tasks += [dict(task_id=f"{part}|{r}|{kind}|{i}", part=part, response=r, kind=kind, budget=a.budget,
                               path=str(a.data), instances=(i, min(i + step, n))) for i in range(0, n, step)]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
