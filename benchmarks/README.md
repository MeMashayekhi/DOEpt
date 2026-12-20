# Benchmark scripts (not part of the installed package)

Run these from the root of a source checkout:

```bash
uv sync --extra train
uv run python benchmarks/generate_designs.py     # first time only
uv run python benchmarks/run_meta_experiment.py
```

`run_meta_experiment.py` validates and optimizes the meta-runs listed in
`SELECTED_META_RUNS` and writes to `output/<trial name>/` (git-ignored). Meta-runs that
already have results there are skipped. `run_meta_experiment.ipynb` does the same
interactively.

`generate_designs.py` writes the designs to `designs/` and keeps any that are already there.
CSV files are not stored in git, and run order and the random design are random, so a fresh
checkout gets different designs from those used in the paper.
