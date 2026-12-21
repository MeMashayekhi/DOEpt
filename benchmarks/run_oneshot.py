"""Study 1: one-shot designs at equal run counts on synthetic problems.

For each structured design (DSD, Plackett-Burman, resolution V fractional factorial) and
each shrinkage level, the best value found is compared with Latin hypercube, Sobol' and
uniform random designs of the same size, shrunk in the same way.

    uv run --group bench python benchmarks/run_oneshot.py            # full study
    uv run --group bench python benchmarks/run_oneshot.py --quick    # smoke test

Results: output/oneshot/results.jsonl (one row per design, shrink and instance).
"""

from runner import single_threaded

single_threaded()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from problems import LOCATIONS, SYNTHETIC, synthetic  # noqa: E402
from runner import default_workers, run_tasks, write_config  # noqa: E402

from doept.designs import coded_design, design_size, shrink_coded  # noqa: E402

SHRINKS = (1.0, 0.8, 0.6, 0.4, 0.2)
SPACE_FILLING = ("lhs", "sobol", "random")
MAX_FF_RUNS = 128
DESIGN_IDS = {"dsd": 0, "pb": 1, "ff5": 2, "lhs": 3, "sobol": 4, "random": 5}


def groups(space):
    """Structured designs to compare, with their run counts."""
    cat = space.categorical_mask
    out = {"dsd": design_size("dsd", space.dim, cat), "pb": design_size("pb", space.dim)}
    if design_size("ff5", space.dim) <= MAX_FF_RUNS:
        out["ff5"] = design_size("ff5", space.dim)
    return out


def worker(task):
    prob = synthetic(task["problem"], task["dim"], task["instance"], task["location"])
    space, cat = prob.space, prob.space.categorical_mask
    rows = []
    for g, n in groups(space).items():
        for design in (g,) + SPACE_FILLING:
            for shrink in SHRINKS:
                # same base design for every shrink level, so shrink comparisons are paired
                seed = [task["instance"], DESIGN_IDS[g], DESIGN_IDS[design]]
                X = coded_design(design, space.dim, n_runs=n, categorical=cat, seed=np.random.default_rng(seed))
                U = space.snap(space.coded_to_unit(shrink_coded(X, shrink, cat)))
                values = prob.unit_function(U)
                rows.append(
                    dict(
                        problem=task["problem"], dim=task["dim"], location=task["location"],
                        instance=task["instance"], group=g, n=int(len(U)), design=design,
                        shrink=shrink, best=float(np.min(values)), median=float(np.median(values)),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/oneshot"))
    p.add_argument("--problems", nargs="+", default=list(SYNTHETIC))
    p.add_argument("--dims", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--locations", nargs="+", default=list(LOCATIONS))
    p.add_argument("--instances", type=int, default=100)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--quick", action="store_true", help="2 problems, dimension 4, 3 instances")
    a = p.parse_args()
    if a.quick:
        a.problems, a.dims, a.instances = ["sphere", "mixed"], [4], 3
        a.out = a.out.with_name(a.out.name + "_quick")
    write_config(a.out, vars(a) | {"shrinks": SHRINKS})
    tasks = [
        dict(task_id=f"{pr}|{d}|{loc}|{i}", problem=pr, dim=d, location=loc, instance=i)
        for pr in a.problems
        for d in a.dims
        for loc in a.locations
        for i in range(a.instances)
    ]
    run_tasks(tasks, worker, a.out / "results.jsonl", a.workers)


if __name__ == "__main__":
    main()
