#!/usr/bin/env bash
# Runs the LoRA study and its analysis; started by run_paper2.sh. Options go to run_lora.py.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=output/lora
for a in "$@"; do if [[ "$a" == "--quick" ]]; then OUT=output/lora_quick; fi; done
PYTHONPATH=src "${VLLM_ENV:-.venv-vllm}/bin/python" benchmarks/run_lora.py "$@"
uv run --group bench python benchmarks/analyze_lora.py --out "$OUT"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') all done"
