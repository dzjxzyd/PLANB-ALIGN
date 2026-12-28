#!/bin/bash
# Extra check for G1: the same splits again with other training seeds (142.. and 242..), non-canonical sets first. Kept apart from the protocol's runs.
#   repeats.sh <session> <workers>
S=$1; N=$2; cd /workspace/planb
NC="nc-antibacterial nc-hemolytic nc-cpp_pampa"; NAT="toxicity hemolytic antiparasitic antiviral nonfouling"
R="venv/bin/python code/eval/run_bench.py --models B0 B1 B1-noRet --precision bf16"
for i in $(seq 1 $N); do
  tmux new-session -d -s ${S}_$i "source code/scripts/env.sh; { for sets in '$NC' '$NAT'; do for k in 1 2; do $R --datasets \$sets --seed-shift \$((100*k)) --out repeats/r\$k; done; done; } > logs/repeats_${S}_$i.log 2>&1"
done
