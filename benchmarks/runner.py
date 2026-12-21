"""Shared plumbing for the benchmark scripts: parallel tasks, resumable JSON-lines output."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

SINGLE_THREAD = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def single_threaded() -> None:
    """Limit numerical libraries to one thread; call before numpy is imported."""
    for k, v in SINGLE_THREAD.items():
        os.environ.setdefault(k, v)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 2)


def clean(value):
    """JSON-safe value: non-finite floats become None, numpy scalars become Python ones."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    ids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ids.add(json.loads(line)["task_id"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut short by an interrupted run
    return ids


def write_config(out_dir: Path, config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    import doept

    meta = {
        "config": config,
        "doept_version": doept.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
    }
    path = out_dir / "config.json"
    runs = []
    if path.exists():  # a resumed or extended study: keep the settings of the earlier runs
        try:
            old = json.loads(path.read_text())
            runs = old["runs"] if "runs" in old else [old]
        except (ValueError, KeyError):
            runs = []
    with open(path, "w") as f:
        json.dump(clean({"runs": runs + [meta]}), f, indent=2)


def run_tasks(tasks: Iterable[dict], worker: Callable[[dict], list], out_path: Path, workers: int) -> None:
    """Run ``worker`` on every task not already in ``out_path`` and append its rows.

    Each task needs a unique ``task_id``; ``worker`` returns a list of JSON-able rows.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out_path)
    todo = [t for t in tasks if t["task_id"] not in finished]
    total = len(todo) + len(finished)
    print(f"{len(finished)} of {total} tasks already done; running {len(todo)} with {workers} workers", flush=True)
    if not todo:
        return
    start = time.time()
    step = max(1, len(todo) // 20)
    with open(out_path, "a") as out:
        if workers <= 1:
            results = ((t, worker(t)) for t in todo)
            for i, (task, rows) in enumerate(results, 1):
                _write(out, task, rows)
                _progress(i, len(todo), step, start)
            return
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = {pool.submit(worker, t): t for t in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                _write(out, futures[fut], fut.result())
                _progress(i, len(todo), step, start)


def _write(out, task, rows) -> None:
    for row in rows:
        out.write(json.dumps(clean({"task_id": task["task_id"], **row})) + "\n")
    out.flush()


def _progress(i: int, n: int, step: int, start: float) -> None:
    if i % step == 0 or i == n:
        el = time.time() - start
        print(f"  {i}/{n} tasks, {el:.0f}s elapsed, ~{el / i * (n - i):.0f}s left", flush=True)


def load_rows(path: Path):
    """All rows of a results file as a pandas DataFrame."""
    import pandas as pd

    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(rows)
