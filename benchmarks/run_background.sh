#!/usr/bin/env bash
# Runs run_all.sh detached from the terminal, so it continues after SSH disconnects or the
# computer you connected from is shut down. macOS only (uses caffeinate to prevent sleep).
#
#   bash benchmarks/run_background.sh start [--quick]   # start, or resume an interrupted run
#   bash benchmarks/run_background.sh status            # is it running, and how far is it
#   bash benchmarks/run_background.sh log               # follow the log (Ctrl-C stops following only)
#   bash benchmarks/run_background.sh stop              # stop; "start" resumes it
#
# WORKERS, MANUSCRIPT, VLLM_ENV and SKIP_VLLM are passed on to run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
JOB="${JOB:-run_all}"  # the script to run, benchmarks/$JOB.sh
LOG=output/$JOB.log
PID=output/$JOB.pid
mkdir -p output

running() {
  [[ -f "$PID" ]] && ps -o command= -p "$(cat "$PID")" 2>/dev/null | grep -q "$JOB.sh"
}

case "${1:-}" in
  start)
    if running; then echo "already running (pid $(cat "$PID"))"; exit 1; fi
    for other in output/*.pid; do  # two studies at once would disturb each other's timings
      [[ "$other" == "$PID" || ! -f "$other" ]] && continue
      if ps -o command= -p "$(cat "$other")" 2>/dev/null | grep -q "benchmarks/$(basename "$other" .pid).sh"; then
        echo "another study is running: $(basename "$other" .pid) (pid $(cat "$other"))"; exit 1
      fi
    done
    shift
    echo "##### $(date '+%Y-%m-%d %H:%M:%S') start $*" >> "$LOG"
    # setsid gives the run its own session, so closing the terminal does not reach it
    nohup perl -MPOSIX -e '$SIG{INT} = "DEFAULT"; POSIX::setsid() != -1 or die "setsid: $!"; exec @ARGV or die "exec: $!"' \
      caffeinate -ims bash "benchmarks/$JOB.sh" "$@" < /dev/null >> "$LOG" 2>&1 &
    echo $! > "$PID"
    sleep 1
    if running; then echo "started (pid $(cat "$PID")); log: $LOG"; else echo "failed to start:"; tail "$LOG"; exit 1; fi
    ;;
  status)
    if running; then echo "RUNNING (pid $(cat "$PID"))"; else echo "NOT RUNNING"; fi
    for f in output/*/results.jsonl; do [[ -f "$f" ]] && echo "  $(wc -l < "$f" | tr -d ' ') rows  $f"; done
    echo "last lines of $LOG:"; tail -n 5 "$LOG" 2>/dev/null || true
    ;;
  log) exec tail -n 40 -f "$LOG" ;;
  stop)
    if ! running; then echo "not running"; exit 0; fi
    p="$(cat "$PID")"
    kill -INT -- "-$p"  # the whole process group; SIGINT lets the vLLM study stop its server
    for _ in $(seq 60); do running || break; sleep 0.5; done
    if running; then kill -TERM -- "-$p"; fi
    echo "stopped; run start to resume"
    ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
