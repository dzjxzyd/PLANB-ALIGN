#!/bin/bash
# the one split of check 2 outside the limit (E. coli MIC, split 4), twice more with each code, real FP32
source /workspace/planb/code/scripts/env.sh
export PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
for r in a b; do
  PLANB_OUT=rep_official_fp32_$r venv/bin/python code/eval/check_official.py esm antimicrobial_E_coli_mic 4 > logs/rep4_o$r.log 2>&1 &
  venv/bin/python code/eval/run_bench.py --models ESM2-8M --datasets antimicrobial_E_coli_mic --folds 4 --out checks/rep_own_fp32_$r > logs/rep4_w$r.log 2>&1 &
done
wait; echo done > logs/rep4.done
