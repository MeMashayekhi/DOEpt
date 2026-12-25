"""Study 4, measurements: a real vLLM server under a fixed workload.

Three sets of configurations are measured in one random order, one server at a time:

* ``reference``: scrambled Sobol' points over the whole space, used to fit an emulator and to
  decide which settings matter;
* ``dsd``: independent randomizations of the unshrunk definitive screening design, analysed
  only on their own measurements;
* ``centre``: the centre configuration, repeated through the study to measure noise and drift.

Needs an environment with vLLM (see benchmarks/README.md); nothing else should use the GPU.

    python benchmarks/run_vllm.py            # full study
    python benchmarks/run_vllm.py --quick    # smoke test

Results: output/vllm/results.jsonl (one row per configuration). Analysis: analyze_vllm.py.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner import run_tasks, write_config  # noqa: E402
from serving import SPACE, Workload, evaluate  # noqa: E402

from doept.designs import coded_design  # noqa: E402

CENTRE = SPACE.decode(SPACE.snap(np.full(SPACE.dim, 0.5))) | {"prefix_caching": "on", "async_scheduling": "on"}


def configurations(name: str, n: int | None, seed) -> list:
    X = coded_design(name, SPACE.dim, n_runs=n, categorical=SPACE.categorical_mask, seed=np.random.default_rng(seed))
    return [SPACE.decode(u) for u in SPACE.snap(SPACE.coded_to_unit(X))]


def build_tasks(a) -> list:
    tasks = [dict(task_id=f"reference|{i}", kind="reference", rep=0, config=c)
             for i, c in enumerate(configurations("sobol", a.reference, [4, 0]))]
    for r in range(a.dsd):
        tasks += [dict(task_id=f"dsd|{r}|{i}", kind="dsd", rep=r, config=c)
                  for i, c in enumerate(configurations("dsd", None, [4, 1, r]))]
    tasks = [tasks[i] for i in np.random.default_rng(4).permutation(len(tasks))]
    if a.centre:
        for i, pos in enumerate(np.linspace(0, len(tasks), a.centre).round().astype(int)):
            tasks.insert(pos + i, dict(task_id=f"centre|{i}", kind="centre", rep=i, config=CENTRE))
    return [t | dict(vllm=a.vllm, out=str(a.out), rate=a.rate) for t in tasks]


def worker(task) -> list:
    log = Path(task["out"]) / "logs" / (task["task_id"].replace("|", "-") + ".log")
    r = evaluate(task["config"], Workload(rate=task["rate"]), task["vllm"], log)
    return [dict(kind=task["kind"], rep=task["rep"], **r)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("output/vllm"))
    p.add_argument("--vllm", default=shutil.which("vllm", path=str(Path(sys.executable).parent)) or "vllm")
    p.add_argument("--reference", type=int, default=128)
    p.add_argument("--dsd", type=int, default=4, help="independent definitive screening designs")
    p.add_argument("--centre", type=int, default=14)
    p.add_argument("--rate", type=float, default=Workload.rate, help="requests per second")
    p.add_argument("--quick", action="store_true", help="2 reference points and 1 centre run")
    a = p.parse_args()
    if a.quick:
        a.reference, a.dsd, a.centre = 2, 0, 1
        a.out = a.out.with_name(a.out.name + "_quick")
    write_config(a.out, vars(a))
    run_tasks(build_tasks(a), worker, a.out / "results.jsonl", workers=1)


if __name__ == "__main__":
    main()
