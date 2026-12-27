"""LoRA training runs that cover the whole search space of one language model, from which
``run_llm.py`` builds an emulator.

    PYTHONPATH=src .venv-vllm/bin/python benchmarks/collect_lora.py --model smollm2-360m [--limit N]

128 Sobol' points and three definitive screening designs, in random order, are followed by 48
points near the best 12 so far, so the good region is well covered too. Results:
output/llm/<model>.jsonl, one row per training run. ``--repeat`` then trains 8 of the
configurations three more times with other seeds, to measure the noise
(output/llm/<model>_repeats.jsonl). A stopped collection continues where it was.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import MODELS, N_TEST, N_TRAIN, N_VAL, evaluate, load_task, make_space  # noqa: E402
from runner import clean  # noqa: E402

from doept.designs import coded_design  # noqa: E402

TASK, INSTANCE, N_LOCAL = "emotion", 0, 48


def broad(space):
    """(kind, point) pairs of the first stage, in random order."""
    rng = np.random.default_rng(30)
    out = [("sobol", u) for u in space.coded_to_unit(coded_design("sobol", space.dim, n_runs=128, seed=rng))]
    for _ in range(3):
        out += [("dsd", u) for u in space.coded_to_unit(coded_design("dsd", space.dim, seed=rng, randomize=True))]
    return [out[i] for i in rng.permutation(len(out))]


def repeat(model, rows, path):
    """Train 8 configurations, spread evenly over those with an error below 50%, with 3 more seeds."""
    good = sorted((r for r in rows if r["val_error"] < 0.5), key=lambda r: r["val_error"])
    chosen = [good[i] for i in np.linspace(0, len(good) - 1, 8).round().astype(int)]
    done = len(path.read_text().splitlines()) if path.exists() else 0
    for r, seed in [(r, s) for s in (1, 2, 3) for r in chosen][done:]:
        out = evaluate(r["config"], TASK, INSTANCE, (N_TRAIN, N_VAL, N_TEST), model, seed)
        row = clean(dict(run=r["run"], seed=seed, model=model, task=TASK, config=r["config"], **out))
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{model} run {r['run']} seed {seed}: error {r['val_error']} then {row['val_error']}, {row['seconds']:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--limit", type=int, default=10**9, help="stop after this many runs in total")
    p.add_argument("--out", type=Path, default=Path("output/llm"))
    p.add_argument("--repeat", action="store_true", help="also repeat 8 configurations")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path, space = a.out / f"{a.model}.jsonl", make_space(a.model)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    first = broad(space)
    load_task(TASK, INSTANCE, N_TRAIN, N_VAL, N_TEST, a.model)
    while len(rows) < min(a.limit, len(first) + N_LOCAL):
        i = len(rows)
        if i < len(first):
            kind, u = first[i]
        else:
            rng = np.random.default_rng([31, i])
            best = sorted((r for r in rows[: len(first)] if r["val_nll"] is not None), key=lambda r: r["val_nll"])[:12]
            kind, u = "local", space.encode(best[i % 12]["config"]) + rng.normal(0.0, 0.12, space.dim)
        config = space.decode(np.clip(u, 0.0, 1.0))
        row = clean(dict(run=i, kind=kind, model=a.model, task=TASK, config=config,
                         **evaluate(config, TASK, INSTANCE, (N_TRAIN, N_VAL, N_TEST), a.model)))
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"{a.model} {i + 1}/{len(first) + N_LOCAL} {kind}: nll {row['val_nll']}, error {row['val_error']}, "
              f"{row['seconds']:.0f}s, {row['peak_gb']:.1f} GB", flush=True)
    if a.repeat:
        repeat(a.model, rows, a.out / f"{a.model}_repeats.jsonl")


if __name__ == "__main__":
    main()
