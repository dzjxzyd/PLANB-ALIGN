#!/bin/bash
# alignment checks 1 and 3: 15 official ESM2-8M runs (5 at a time) and 5 official random forests
cd /workspace/planb; source code/scripts/mps.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRANSFORMERS_VERBOSITY=error HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore PEPBENCHMARK_LOGLEVEL=WARNING
seq 0 4 | xargs -P 5 -I{} venv/bin/python code/eval/check_official.py rf {} > logs/check_rf.log 2>&1 &
for f in 0 1 2 3 4; do for d in antiviral nonfouling antimicrobial_E_coli_mic; do echo $d $f; done; done | xargs -P 5 -L 1 venv/bin/python code/eval/check_official.py esm > logs/check_esm.log 2>&1
wait; echo finished > logs/check_official.done
