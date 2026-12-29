#!/bin/bash
# dry run of the report tables on made-up B1 data, in a separate root that is removed at the end
R=/dev/shm/planb_dryrun; rm -rf $R; mkdir -p $R/results/runs; cd /workspace/planb
for x in data third_party hf runs; do ln -s /workspace/planb/$x $R/$x; done
cp -r results/diag.csv results/modification_probe.csv results/probe $R/results/; cp -r results/runs/P results/runs/B0 $R/results/runs/
for t in B1 B1-noRet; do cp -r results/runs/B0 $R/results/runs/$t; sed -i "s/\"model_tag\": \"B0\"/\"model_tag\": \"$t\"/" $R/results/runs/$t/*.json; done
mv $R/results/probe/untrained $R/results/probe/B1; sed -i 's/"model_tag": "untrained"/"model_tag": "B1"/' $R/results/probe/B1/*.json
cd code; export PLANB_ROOT=$R
../venv/bin/python eval/collect.py --compare B1 B0 --compare B1 B1-noRet --compare B1-noRet B0 --compare B1 P > $R/collect.txt 2>&1; tail -n 12 $R/collect.txt | cut -c1-170
../venv/bin/python -m eval.g1_tables 2>&1 | cut -c1-230
rm -rf $R
