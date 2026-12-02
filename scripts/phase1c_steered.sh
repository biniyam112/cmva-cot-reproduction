#!/usr/bin/env bash
# Phase 1c: Phase 1b repeated with Qwen3-1.7B as the generator.
# Waits for Phase 2 (single GPU). Generation: normal vLLM first, then enforce_eager if it fails (memory).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"
OUTREL=results/phase1c; LOGS="$OUTREL/logs"; CANDS=data/generated/phase1c_steered_q17b_dev2k.parquet
mkdir -p "$LOGS"
while pgrep -f phase2_agents.sh > /dev/null; do sleep 30; done
echo "=== start $(date +%T)"
if [ ! -f "$CANDS" ]; then
    # default settings do not fit 1.7B in the 0.70 cap (no KV-cache room); compact = smaller scheduling buffers.
    # Longest prompt+output is 196 tokens, so max-model-len 256 truncates nothing.
    COMPACT="--max-model-len 256 --max-num-seqs 64 --max-num-batched-tokens 1024"
    for mode in compact compact_eager; do
        extra="$COMPACT"; [ "$mode" = compact_eager ] && extra="$COMPACT --enforce-eager"
        echo "--- generation ($mode) $(date +%T)"
        timeout 3600 "$PY" -I -m cmva.agents.gen_steered --model Qwen/Qwen3-1.7B $extra --out "$CANDS" > "$LOGS/gen_$mode.log" 2>&1 && break
        echo "  generation ($mode) failed (exit $?)"; grep -E "Error|memory" "$LOGS/gen_$mode.log" | tail -3 | sed 's/^/    /'
        pkill -9 -f "cmva.agents.gen_steered" 2>/dev/null; sleep 10
    done
    [ -f "$CANDS" ] || { echo "GENERATION FAILED"; exit 1; }
    grep -E '"(seconds|rows)"' "$LOGS"/gen_*.log
fi
echo "=== scoring $(date +%T)"
timeout 3600 "$PY" -I -m cmva.reward.steered score --cands "$CANDS" --out "$OUTREL" > "$LOGS/score.log" 2>&1 \
    || { echo "SCORING FAILED (exit $?)"; tail -5 "$LOGS/score.log"; exit 1; }
grep -c "^scored" "$LOGS/score.log"
echo "=== analysis $(date +%T)"
"$PY" -I -m cmva.reward.steered analyze --cands "$CANDS" --out "$OUTREL" 2>&1 | tee "$LOGS/analyze.log"
"$PY" -I -m cmva.reward.steered manipulation --cands "$CANDS" --out "$OUTREL" 2>&1 | tee "$LOGS/manipulation.log"
echo "ALL DONE $(date +%T)"
