#!/bin/bash
# same code, same seed, twice each: does deterministic mode really repeat?
cd /workspace/planb; source code/scripts/mps.sh
export PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
for r in a b; do
  PLANB_OUT=rep_official_$r venv/bin/python code/eval/check_official.py esm antimicrobial_E_coli_mic 1 > logs/rep_o$r.log 2>&1 &
  venv/bin/python code/eval/run_bench.py --models ESM2-8M --datasets antimicrobial_E_coli_mic --folds 1 --out checks/rep_own_$r > logs/rep_w$r.log 2>&1 &
done
wait; echo finished > logs/rep.done
