#!/bin/bash
# alignment check 2, again with deterministic GPU kernels: official runner and own code, 15 runs each
cd /workspace/planb; source code/scripts/mps.sh
export PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
export PLANB_OUT=official_det
for f in 1 3 0 2 4; do for d in antiviral antimicrobial_E_coli_mic nonfouling; do echo $d $f; done; done > logs/check2_jobs.txt
xargs -P 5 -L 1 venv/bin/python code/eval/check_official.py esm < logs/check2_jobs.txt > logs/check2_det_official.log 2>&1 &
for i in 1 2 3 4 5; do venv/bin/python code/eval/run_bench.py --models ESM2-8M --datasets check --out checks/own_det --folds 1 3 0 2 4 > logs/check2_det_own_$i.log 2>&1 & done
wait; echo finished > logs/check2_det.done
