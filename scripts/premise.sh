#!/bin/bash
# What helps on modified peptides? Extra controls on nc-cpp_pampa, three seeds per split: PepBERT on the natural-analogue sequence, and both networks without pretraining.
cd /workspace/planb
for s in 0 1 2; do
  code/scripts/bench.sh prA$s 1 --models P P-scratch --datasets nc-cpp_pampa --precision fp32 --analogues --seed-shift ${s}00 --out extra/s$s
  code/scripts/bench.sh prB$s 1 --models B0-scratch --datasets nc-cpp_pampa --precision bf16 --seed-shift ${s}00 --out extra/s$s
done
