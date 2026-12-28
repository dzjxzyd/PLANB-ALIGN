#!/bin/bash
# bench.sh <session> <workers> <run_bench.py arguments...>: several fine-tuning processes on one task list, each in its own tmux window
S=$1; N=$2; shift 2
cd /workspace/planb; source code/scripts/mps.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
for i in $(seq 1 $N); do tmux new-session -d -s ${S}_$i "venv/bin/python code/eval/run_bench.py $* > logs/bench_${S}_$i.log 2>&1"; done
