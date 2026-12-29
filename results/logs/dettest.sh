#!/bin/bash
cd /workspace/planb; source code/scripts/mps.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=ERROR
venv/bin/python code/eval/run_bench.py --models B0 --datasets hemolytic --folds 0 --out checks/b0_plain > logs/dt_plain.log 2>&1 &
PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 venv/bin/python code/eval/run_bench.py --models B0 --datasets hemolytic --folds 0 --out checks/b0_det > logs/dt_det.log 2>&1 &
PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 venv/bin/python code/eval/run_bench.py --models P --datasets hemolytic --folds 0 --out checks/p_det > logs/dt_p.log 2>&1 &
wait; echo finished > logs/dt.done
