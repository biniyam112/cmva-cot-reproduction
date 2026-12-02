#!/usr/bin/env bash
# Phase 1: independent judges = ModernBERT-base, one per foundation, trained on Social-Chem train HALF B
# (disjoint from the RMs' half A). Same recipe as the RMs (2 epochs, lr 2e-5, eff. batch 32, accum 2 + grad ckpt).
# Seeds 50 + foundation index. Waits for the Phase 1a seed run to finish first (GPU is single-tenant).
# Adequacy rule: judge dev AUROC within 0.03 of the matching RM, else switch to ModernBERT-large.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"
CKPT="$HOME/cmva/ckpt/judge"; LOGS="results/phase1_judge/logs"
STALL_S=${STALL_S:-600}
mkdir -p "$CKPT" "$LOGS"
FOUNDS=(care fairness loyalty authority sanctity)

while pgrep -f phase1a_seeds.sh > /dev/null; do sleep 30; done
echo "=== start $(date +%T)"

train_watch() {  # $1 = log file, rest = train_rm args
    local log=$1; shift
    "$PY" -I -m cmva.reward.train_rm "$@" > "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 30
        local age=$(( $(date +%s) - $(stat -c %Y "$log") ))
        if [ "$age" -gt "$STALL_S" ]; then
            echo "  STALL: no log output for ${age}s at $(date +%T); killing $pid"
            kill "$pid"; sleep 10; kill -9 "$pid" 2>/dev/null
            break
        fi
    done
    wait "$pid" 2>/dev/null
    grep -E "train=|dev ep|done in|Error" "$log" | sed 's/^/  /'
}

fail=0
for i in 0 1 2 3 4; do
    f=${FOUNDS[$i]}; s=$((50 + i)); name="judge_${f}_B_s${s}"; out="$CKPT/$name"
    if [ -f "$out/train_info.json" ]; then echo "--- $name: done, skip"; continue; fi
    for attempt in 1 2; do
        echo "--- $name (attempt $attempt) $(date +%T)"
        rm -rf "$out"
        train_watch "$LOGS/$name.log" --foundation "$f" --half B --seed "$s" --model answerdotai/ModernBERT-base \
            --grad-accum 2 --grad-ckpt --out "$out"
        [ -f "$out/train_info.json" ] && break
    done
    [ -f "$out/train_info.json" ] || { echo "FAILED: $name"; fail=1; }
done
[ "$fail" = 0 ] && echo "ALL DONE $(date +%T)" || echo "DONE WITH FAILURES $(date +%T)"
