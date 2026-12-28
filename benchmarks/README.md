# Benchmarks

Scripts for the study of the paper. They are not part of the installed package. Run them from
the repository root.

## The paper: tuning LLMs

`run_llm.py` tunes the LoRA settings of five models with 30 training runs, on emulators: those of
the BoLT benchmark for Qwen3-8B and Qwen3-4B (`llm_tasks.py` downloads them, 17 MB), and our own for
OLMo-2-1B, Qwen3-0.6B and SmolLM2-360M (`fit_emulators.py` builds them from the training runs). It
compares DSD+BO with random search, TPE, BoTorch and BO from other first runs; 200 seeds take about
ten minutes. `--typical-noise` repeats it with the median noise.

```bash
uv run --group bench python benchmarks/fit_emulators.py             # output/llm/emulators/
uv run --group bench --with botorch python benchmarks/run_llm.py    # output/llm/results.jsonl
uv run --group bench --with botorch python benchmarks/run_llm.py --typical-noise \
  --tasks qwen3-0.6b smollm2-360m olmo2-1b --out output/llm/typical_noise
uv run --group bench python benchmarks/analyze_llm.py \
  --sensitivity output/llm/typical_noise/results.jsonl --manuscript ../manuscripts/DOEpt
```

`collect_lora.py` makes real LoRA training runs of three smaller models (SmolLM2-360M, Qwen3-0.6B,
OLMo-2-1B) that cover the whole search space, to build emulators of them. It needs the
environment below and takes one to two hours per model; `--repeat` also measures the noise.

Runs are single-threaded and seeded, results are appended to `results.jsonl` as each task
finishes, and finished tasks are skipped, so an interrupted study can be resumed by running the
same command again. `config.json` records the settings, versions and command of a run.

| File | Content |
|---|---|
| `run_llm.py`, `analyze_llm.py` | The study; its table, tests and figure |
| `llm_tasks.py` | The tuning tasks |
| `methods.py` | Random search and TPE |
| `fit_emulators.py` | The emulators of our own training runs |
| `collect_lora.py`, `finetune.py` | Real LoRA training runs; one training run |
| `runner.py` | Parallel, resumable tasks |

### Environment for the training runs

They need Apple silicon and their own environment (MLX comes with vLLM). Nothing else should use
the GPU meanwhile.

```bash
uv venv --python 3.12 .venv-vllm
uv pip install -p .venv-vllm/bin/python --no-deps --prerelease allow \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/nightly/cpu \
  -r benchmarks/vllm-requirements.txt
```

## ARCH meta-experiment

`arch/` holds the neural-network meta-experiment of Mashayekhi and Allen (2025), with fixes
listed in `CHANGELOG.md`. It needs TensorFlow: `uv sync --group arch`.

```bash
uv run --group arch python benchmarks/arch/generate_designs.py      # keeps existing CSVs
uv run --group arch python benchmarks/arch/run_meta_experiment.py   # output/<trial name>/
```

`arch/audit_2023_results.py` checks whether the learning rate had any effect in the
results of 2023 (see its docstring for how to get them out of the git history).
