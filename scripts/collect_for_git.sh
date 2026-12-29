#!/bin/bash
# Run on Sonic: copy everything except weights and mails from ../results-PLANB-ALIGN into results/ of this repository
cd "$(dirname "$0")/.." && mkdir -p results
rsync -a --delete --prune-empty-dirs --exclude='*.safetensors' --exclude='*.pt' --exclude='*.eml' --exclude='runs/untrained/' --exclude='runs/speed_noret/' --exclude='/runs/*/final/' --exclude='step_*/' --exclude='*.lock' ../results-PLANB-ALIGN/ results/
du -sh results; find results -type f | wc -l; find results -type f -size +20M
