#!/bin/bash
# Everything up to decision point G1, in order: B1 (already running) -> B1-noRet, with the evaluation of each model as soon as it is ready.
# Stops with a message in logs/chain.log if a training run cannot be completed. Nothing of stage 2 is started here.
cd /workspace/planb
say() { echo "$(date '+%F %T') $*" | tee -a logs/chain.log; }
train() {  # train <run>: start it, or continue it from its last checkpoint, at most three times
  for try in 1 2 3; do
    [ -e runs/$1/finished ] && return 0
    if tmux has-session -t "=$1" 2>/dev/null; then say "$1 is already running"; else
      say "start $1 (attempt $try)"
      tmux new-session -d -s "$1" "cd code; OMP_NUM_THREADS=1 ../venv/bin/python train/train_align.py --config configs/$1.json >> ../logs/train_$1.log 2>&1"
    fi
    while tmux has-session -t "=$1" 2>/dev/null; do sleep 10; done
  done
  [ -e runs/$1/finished ]
}
evaluate() {  # evaluate <run> <workers>: quick subset, plus the linear probes on all 26 natural sets
  say "evaluate $1"
  code/scripts/bench.sh q10_$1 $2 --models $1 --datasets q10 --precision bf16
  tmux new-session -d -s probe_$1 "source code/scripts/env.sh; cd code; ../venv/bin/python -m eval.probe $1 --jobs 3 > ../logs/probe_$1.log 2>&1"
}
settled() { while tmux ls 2>/dev/null | grep -q "^$1"; do sleep 10; done; }
train B1 || { say "B1 did not finish, stopping"; exit 1; }
evaluate B1 2
train B1-noRet || { say "B1-noRet did not finish, stopping"; exit 1; }
settled q10_B1_
evaluate B1-noRet 3
settled q10_; settled probe_
cd code && ../venv/bin/python -m diag.modification_probe B0 B1/final B1-noRet/final > ../logs/modification_probe.log 2>&1; cd ..
venv/bin/python code/eval/collect.py --compare B1 B0 --compare B1 B1-noRet --compare B1-noRet B0 --compare B1 P > logs/collect.log 2>&1
say "everything up to G1 is done"
