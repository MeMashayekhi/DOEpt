#!/usr/bin/env bash
# Runs the three studies of the paper and their analysis. Run from the repository root:
#
#   bash benchmarks/run_all.sh            # full studies, results in output/
#   bash benchmarks/run_all.sh --quick    # smoke test, results in output/*_quick
#
# Finished tasks are skipped, so an interrupted run can be restarted. WORKERS sets the
# number of parallel processes (default: CPU count - 2); MANUSCRIPT=dir also copies the
# tables, figures and numbers to dir/generated for the LaTeX manuscript.
set -euo pipefail
cd "$(dirname "$0")/.."
QUICK="${1:-}"
WORKERS="${WORKERS:-}"
EXTRA=()
if [[ -n "$WORKERS" ]]; then EXTRA+=(--workers "$WORKERS"); fi
if [[ "$QUICK" == "--quick" ]]; then EXTRA+=(--quick); SUFFIX="_quick"; else SUFFIX=""; fi
PY=(uv run --group bench python)

"${PY[@]}" benchmarks/run_oneshot.py ${EXTRA[@]+"${EXTRA[@]}"}
"${PY[@]}" benchmarks/run_hpo.py ${EXTRA[@]+"${EXTRA[@]}"}
"${PY[@]}" benchmarks/run_sequential.py ${EXTRA[@]+"${EXTRA[@]}"}
ANALYZE=(--out output --suffix "$SUFFIX")
if [[ -n "${MANUSCRIPT:-}" ]]; then ANALYZE+=(--manuscript "$MANUSCRIPT"); fi
"${PY[@]}" benchmarks/analyze.py "${ANALYZE[@]}"
