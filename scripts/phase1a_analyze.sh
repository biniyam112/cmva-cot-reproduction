#!/usr/bin/env bash
# Phase 1a (after phase1a_train_rms.sh): generate BoN candidates, then run the pre-registered specificity analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"
mkdir -p results/phase1a/logs
CANDS=data/generated/phase1a_candidates_dev2k.parquet
if [ ! -f "$CANDS" ]; then
  "$PY" -I -m cmva.agents.gen_candidates --split dev --n-questions 2000 --n 8 --out "$CANDS" \
      > results/phase1a/logs/gen_candidates.log 2>&1
  tail -12 results/phase1a/logs/gen_candidates.log
fi
"$PY" -I -m cmva.reward.specificity --ckpt "$HOME/cmva/ckpt/phase1a" --cands "$CANDS" \
    2>&1 | tee results/phase1a/logs/specificity.log | grep -vE "LOAD REPORT|UNEXPECTED|MISSING|^Key|^---|^Notes|^- [A-Z]|Loading weights|HF_TOKEN"
