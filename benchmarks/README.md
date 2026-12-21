# Benchmarks

Scripts for the studies of the paper. They are not part of the installed package. Run them
from the repository root after `uv sync --group bench`.

| Script | Study | Results |
|---|---|---|
| `run_oneshot.py` | 1. One-shot designs at equal run counts, with shrinkage (synthetic problems) | `output/oneshot/` |
| `run_sequential.py` | 2. Initial design x continuation strategy vs random, Sobol' and TPE (synthetic) | `output/sequential/` |
| `run_hpo.py` | 3. Tuning an MLP with 8 hyperparameters on four scikit-learn datasets | `output/hpo/` |
| `analyze.py` | Tables, figures and LaTeX macros for the paper | `output/<study>/analysis/` |
| `run_all.sh` | All of the above | |

```bash
bash benchmarks/run_all.sh --quick   # smoke test, about a minute: output/*_quick
bash benchmarks/run_all.sh           # full studies: output/oneshot, output/sequential, output/hpo
MANUSCRIPT=manuscript bash benchmarks/run_all.sh   # also copy tables and figures to manuscript/generated
```

Each script takes `--workers` (default: CPU count - 2), `--out` and options that narrow the
study (`--problems`, `--dims`, `--instances`, `--methods`, ...; see `--help`). Runs are
single-threaded and seeded, results are appended to `results.jsonl` as each task finishes,
and finished tasks are skipped, so an interrupted study can be resumed by running the same
command again. `config.json` records the settings, versions and command of a run.

Problem definitions are in `problems.py` and the compared methods in `methods.py`.

## ARCH meta-experiment

`arch/` holds the neural-network meta-experiment of Mashayekhi and Allen (2025), with fixes
listed in `CHANGELOG.md`. It needs TensorFlow: `uv sync --group arch`.

```bash
uv run --group arch python benchmarks/arch/generate_designs.py      # keeps existing CSVs
uv run --group arch python benchmarks/arch/run_meta_experiment.py   # output/<trial name>/
```

`arch/audit_2023_results.py` checks whether the learning rate had any effect in the
results of 2023 (see its docstring for how to get them out of the git history).
