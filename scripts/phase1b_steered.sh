#!/usr/bin/env bash
# Phase 1b: value-steered candidates -> score with 15 full-size RMs -> analyze.
# Waits for the judge training to finish (single GPU). Hard timeouts guard against GPU driver-reset hangs.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"
LOGS="results/phase1b/logs"; CANDS=data/generated/phase1b_steered_dev2k.parquet
mkdir -p "$LOGS"
while pgrep -f phase1_judge.sh > /dev/null; do sleep 30; done
echo "=== start $(date +%T)"
if [ ! -f "$CANDS" ]; then
    timeout 1800 "$PY" -I -m cmva.agents.gen_steered --out "$CANDS" > "$LOGS/gen.log" 2>&1 \
        || { echo "GENERATION FAILED (exit $?)"; tail -5 "$LOGS/gen.log"; exit 1; }
    grep -E '"(seconds|rows)"' "$LOGS/gen.log"
fi
echo "=== scoring $(date +%T)"
timeout 3600 "$PY" -I -m cmva.reward.steered score > "$LOGS/score.log" 2>&1 \
    || { echo "SCORING FAILED (exit $?)"; tail -5 "$LOGS/score.log"; exit 1; }
grep -c "^scored" "$LOGS/score.log"
echo "=== analysis $(date +%T)"
"$PY" -I -m cmva.reward.steered analyze 2>&1 | tee "$LOGS/analyze.log"
echo "ALL DONE $(date +%T)"
