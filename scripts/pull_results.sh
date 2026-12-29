#!/bin/bash
# Run on Sonic: copy results, logs and final checkpoints from the rented GPU machine. Nothing is deleted on either side.
[ $# = 3 ] || { echo "usage: pull_results.sh <user@host> <port> <key file>"; exit 1; }
HOST=$1; PORT=$2; KEY=$3
OUT=$(cd "$(dirname "$0")/../.." && pwd)/results-PLANB-ALIGN
mkdir -p "$OUT/runs"
E="ssh -i $KEY -p $PORT -o BatchMode=yes"
rsync -a -e "$E" $HOST:/workspace/planb/results/ "$OUT/" 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
rsync -a -e "$E" --include='*/' --include='log.jsonl' --include='config*.json' --include='finished' --include='final/***' --exclude='*' --prune-empty-dirs $HOST:/workspace/planb/runs/ "$OUT/runs/" 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
rsync -a -e "$E" --include='pip_freeze.txt' --include='prepare_*.log' --include='overlap_*.log' --include='check_*.log' --exclude='*' $HOST:/workspace/planb/logs/ "$OUT/logs/" 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
rsync -a -e "$E" $HOST:/workspace/planb/data/pairs/info.json "$OUT/logs/pairs_info.json" 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
rsync -a -e "$E" $HOST:/workspace/planb/data/retention/info.json "$OUT/logs/retention_info.json" 2>&1 | grep -v -E "^Welcome to vast|^Have fun"
du -sh "$OUT"
