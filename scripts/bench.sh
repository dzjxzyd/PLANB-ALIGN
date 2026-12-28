#!/bin/bash
# bench.sh <session> <workers> <run_bench.py arguments...>: several fine-tuning processes on one task list, each in its own tmux session
# DET=1 bench.sh ...  switches on deterministic GPU kernels (used for P and for the alignment check)
S=$1; N=$2; shift 2
[ -n "$DET" ] && D="export PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8;"
cd /workspace/planb
for i in $(seq 1 $N); do tmux new-session -d -s ${S}_$i "source code/scripts/env.sh; $D venv/bin/python code/eval/run_bench.py $* > logs/bench_${S}_$i.log 2>&1"; done
