#!/bin/bash
# residue.sh <session> <workers> <run_residue.py arguments...>: like bench.sh, for the experiment with residue vectors
S=$1; N=$2; shift 2
cd /workspace/planb
for i in $(seq 1 $N); do tmux new-session -d -s ${S}_$i "source code/scripts/env.sh; venv/bin/python code/eval/run_residue.py $* > logs/residue_${S}_$i.log 2>&1"; done
