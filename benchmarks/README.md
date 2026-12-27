# Benchmarks

Scripts for the study of the paper and for earlier studies. They are not part of the installed
package. Run them from the repository root after `uv sync --group bench`.

## The paper: tuning LLMs

`run_llm.py` tunes the LoRA settings of Qwen3-8B and Qwen3-4B with 30 training runs, on the
emulators of the BoLT benchmark (`llm_tasks.py` downloads them, 17 MB). It compares DSD+BO with
random search, TPE, BoTorch and BO from other first runs; 200 seeds take about three minutes.

```bash
uv run --group bench --with botorch python benchmarks/run_llm.py    # output/llm/results.jsonl
uv run --group bench python benchmarks/analyze_llm.py --manuscript ../manuscripts/DOEpt
```

`collect_lora.py` makes real LoRA training runs of three smaller models (SmolLM2-360M, Qwen3-0.6B,
OLMo-2-1B) that cover the whole search space, to build emulators of them. It needs the vLLM
environment below and takes one to three hours per model.

## Earlier studies

| Script | Study | Results |
|---|---|---|
| `run_oneshot.py` | 1. One-shot designs at equal run counts (synthetic problems) | `output/oneshot/` |
| `run_sequential.py` | 2. Initial design x continuation strategy vs random, Sobol' and TPE (synthetic) | `output/sequential/` |
| `run_hpo.py` | 3. Tuning an MLP with 8 hyperparameters on four scikit-learn datasets | `output/hpo/` |
| `run_screening.py` | 4. Which few of 8 parameters matter, from 17 runs (simulation) | `output/screening/` |
| `run_vllm.py` | 4. Measurements of a real vLLM server (needs `.venv-vllm`, below) | `output/vllm/` |
| `run_vllm_emulated.py` | 4. Many repeats on emulators of those measurements | `output/vllm_emulated/` |
| `time_bo.py` | Seconds BO needs to propose one run (prints a table) | |
| `analyze.py` | Tables, figures and LaTeX macros for the paper | `output/<study>/analysis/` |
| `run_all.sh` | All of the above | |

```bash
bash benchmarks/run_all.sh --quick   # smoke test, about a minute: output/*_quick
bash benchmarks/run_all.sh           # full studies: output/oneshot, output/sequential, output/hpo
MANUSCRIPT=manuscript bash benchmarks/run_all.sh   # also copy tables and figures to manuscript/generated
```

### Running on a remote Mac

`run_background.sh` runs `run_all.sh` detached from the terminal, so it keeps going after the
SSH connection drops or the laptop is shut down. The Mac must stay on.

```bash
bash benchmarks/run_background.sh start    # start, or resume an interrupted run
bash benchmarks/run_background.sh status   # progress
bash benchmarks/run_background.sh log      # follow output/run_all.log
bash benchmarks/run_background.sh stop
```

### vLLM environment

The vLLM study needs Apple silicon and its own environment; `run_all.sh` skips it if
`.venv-vllm` is missing. Nothing else should use the GPU while it runs.

```bash
uv venv --python 3.12 .venv-vllm
uv pip install -p .venv-vllm/bin/python --no-deps --prerelease allow \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  -r benchmarks/vllm-requirements.txt
.venv-vllm/bin/hf download Qwen/Qwen3-0.6B
```

## Paper 2: tuning LoRA

`run_lora.py` tunes eight LoRA settings of Qwen3-0.6B with 30 training runs on two text
classification tasks, with TPE and with LHS+BO. It uses the vLLM environment above;
`finetune.py` is one training run.

```bash
bash benchmarks/run_paper2.sh start --instances 3   # two tasks, 3 repeats
bash benchmarks/run_paper2.sh start                 # 5 repeats; reuses finished runs
bash benchmarks/run_paper2.sh status                # also: log, stop
```

Results are in `output/lora/analysis/`.

### Options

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
