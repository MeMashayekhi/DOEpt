#!/usr/bin/env bash
# Runs the studies of the paper and their analysis. Run from the repository root:
#
#   bash benchmarks/run_all.sh            # full studies, results in output/
#   bash benchmarks/run_all.sh --quick    # smoke test, results in output/*_quick
#
# To keep it running after you log out, use benchmarks/run_background.sh instead.
#
# Finished tasks are skipped, so an interrupted run can be restarted. WORKERS sets the
# number of parallel processes (default: CPU count - 2); MANUSCRIPT=dir also copies the
# tables, figures and numbers to dir/generated for the LaTeX manuscript. The vLLM study runs
# last, alone, if VLLM_ENV (default .venv-vllm) has vLLM; SKIP_VLLM=1 leaves it out.
set -euo pipefail
cd "$(dirname "$0")/.."
QUICK="${1:-}"
WORKERS="${WORKERS:-}"
VLLM_ENV="${VLLM_ENV:-.venv-vllm}"
EXTRA=()
QUICK_ARG=()
if [[ -n "$WORKERS" ]]; then EXTRA+=(--workers "$WORKERS"); fi
if [[ "$QUICK" == "--quick" ]]; then EXTRA+=(--quick); QUICK_ARG=(--quick); SUFFIX="_quick"; else SUFFIX=""; fi
PY=(uv run --group bench python)
ANALYZE=(--out output --suffix "$SUFFIX")
if [[ -n "${MANUSCRIPT:-}" ]]; then ANALYZE+=(--manuscript "$MANUSCRIPT"); fi

step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }

for study in oneshot hpo sequential screening; do
  step "$study"
  "${PY[@]}" "benchmarks/run_$study.py" ${EXTRA[@]+"${EXTRA[@]}"}
done

# Analyse now, so these results are complete even if the vLLM study fails later. That study
# is left out here because its analysis needs the full set of measurements.
step "analysis"
"${PY[@]}" benchmarks/analyze.py "${ANALYZE[@]}" --studies oneshot sequential hpo screening

if [[ -n "${SKIP_VLLM:-}" ]]; then
  step "vllm skipped (SKIP_VLLM is set)"
elif [[ ! -x "$VLLM_ENV/bin/vllm" ]]; then
  step "vllm skipped: no $VLLM_ENV/bin/vllm (see benchmarks/README.md)"
else
  step "vllm measurements"
  PYTHONPATH=src "$VLLM_ENV/bin/python" benchmarks/run_vllm.py ${QUICK_ARG[@]+"${QUICK_ARG[@]}"}
  if [[ -z "$SUFFIX" ]]; then  # the emulators need the full set of measurements
    step "vllm emulated"
    "${PY[@]}" benchmarks/run_vllm_emulated.py ${EXTRA[@]+"${EXTRA[@]}"}
    step "analysis with vllm"
    "${PY[@]}" benchmarks/analyze.py "${ANALYZE[@]}"
  fi
fi
step "all done"
