#!/bin/bash
# residue_final.sh <learning rate of the new layer>: all variants on the benchmark's split (three seeds) and on its random split (one seed)
LR=$1; cd /workspace/planb; O="--new-lr $LR --out residue/final"
mkdir -p results/residue/final/ecfp_split; cp -rn results/residue/letters/ecfp_split/L results/residue/final/ecfp_split/  # same runs, not repeated
cp -rn results/residue/lr$LR/ecfp_split/FDM results/residue/final/ecfp_split/  # the runs that chose the learning rate, first seed
code/scripts/residue.sh rsF 5 --variants FDM F FD FDM-shuffled FDM-scratch --split ecfp_split --shifts 0 100 200 $O
code/scripts/residue.sh rsR 3 --variants L F FD FDM FDM-shuffled B1-noRet B1 B0 --split random_split --shifts 0 $O
