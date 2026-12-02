#!/usr/bin/env bash
# Phase 1a: train the 5 foundation RMs + 1 general RM on Social-Chem train half A (one seed each, distinct seeds).
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT="$HOME/cmva/ckpt/phase1a"; LOGS="results/phase1a/logs"
mkdir -p "$CKPT" "$LOGS"
i=0
for f in care fairness loyalty authority sanctity general; do
  extra=""; [ "$f" = general ] && extra="--max-train 60000"
  echo "=== $f (seed $i) $(date +%T)"
  "$HOME/venvs/cmva/bin/python" -I -m cmva.reward.train_rm --foundation "$f" --half A --seed "$i" $extra \
      --out "$CKPT/rm_${f}_A_s${i}" > "$LOGS/rm_${f}.log" 2>&1
  grep -E "dev ep|done in|Error" "$LOGS/rm_${f}.log"
  i=$((i+1))
done
echo "ALL DONE $(date +%T)"
