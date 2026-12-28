#!/bin/bash
# Alignment checks 1 and 2, the P row and the FP32 side of the bf16 check, all in real FP32 (TF32 off, see env.sh) and with deterministic kernels
source /workspace/planb/code/scripts/env.sh
export PLANB_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PLANB_OUT=official_fp32
for f in 1 3 0 2 4; do for d in antiviral antimicrobial_E_coli_mic nonfouling; do echo $d $f; done; done > logs/fp32_jobs.txt
R="venv/bin/python code/eval/run_bench.py"
xargs -P 2 -L 1 venv/bin/python code/eval/check_official.py esm < logs/fp32_jobs.txt > logs/fp32_official.log 2>&1 &
for i in 1 2; do { $R --models P --datasets q10 --out checks/p_fp32; $R --models ESM2-8M --datasets check --out checks/own_fp32; $R --models B0 --datasets hemolytic --out checks/prec_fp32_true; } > logs/fp32_own_$i.log 2>&1 & done
wait; echo finished > logs/fp32_checks.done
