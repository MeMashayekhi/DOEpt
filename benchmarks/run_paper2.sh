#!/usr/bin/env bash
# Paper 2 (first runs of LoRA fine-tuning), detached from the terminal like run_background.sh:
#
#   bash benchmarks/run_paper2.sh start --pilot   # one task, 3 repeats
#   bash benchmarks/run_paper2.sh start           # full study; reuses the pilot's runs
#   bash benchmarks/run_paper2.sh status | log | stop
#
# Results: output/lora/, with tables and figures in output/lora/analysis/.
JOB=run_lora exec bash "$(dirname "$0")/run_background.sh" "$@"
