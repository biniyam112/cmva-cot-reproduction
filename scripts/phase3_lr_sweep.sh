#!/usr/bin/env bash
# Phase 3 LR sweep: CMVA mode, 20K-row subsample, 1 epoch, lr in {1e-4, 2e-4, 4e-4}, seed 0.
# Log-silence watchdog + one retry per run (GPU driver resets); finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"; CKPT="$HOME/cmva/ckpt/agg/sweep"; LOGS="results/phase3/logs"
STALL_S=${STALL_S:-600}
mkdir -p "$CKPT" "$LOGS"

train_watch() {
    local log=$1; shift
    "$PY" -I -m cmva.aggregator.train_sft "$@" > "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 30
        if [ $(( $(date +%s) - $(stat -c %Y "$log") )) -gt "$STALL_S" ]; then
            echo "  STALL at $(date +%T); killing"; kill "$pid"; sleep 10; kill -9 "$pid" 2>/dev/null; break
        fi
    done
    wait "$pid" 2>/dev/null
}

echo "=== sweep start $(date +%T)"
for lr in 1e-4 2e-4 4e-4; do
    out="$CKPT/cmva_lr${lr}_s0"
    [ -f "$out/train_info.json" ] && { echo "--- lr $lr: done, skip"; continue; }
    for attempt in 1 2; do
        echo "--- lr $lr (attempt $attempt) $(date +%T)"
        rm -rf "$out"
        train_watch "$LOGS/sweep_lr${lr}.log" --mode cmva --max-train 20000 --epochs 1 --lr "$lr" --eval-every 100 \
            --dev-rows 2000 --grad-ckpt --micro-tokens 4800 --seed 0 --out "$out"
        [ -f "$out/train_info.json" ] && break
    done
    grep -E "train=|done in" "$LOGS/sweep_lr${lr}.log" | sed 's/^/  /'
done
echo "=== summary"
for lr in 1e-4 2e-4 4e-4; do
    f="$CKPT/cmva_lr${lr}_s0/train_info.json"
    [ -f "$f" ] && "$PY" -I -c "import json;d=json.load(open('$f'));print('lr $lr  best dev loss %.4f  step-0 %.4f  %s min' % (d['best_dev_loss'], d['dev_loss_step0'], d['minutes']))" \
        || echo "lr $lr  FAILED"
done
echo "ALL DONE $(date +%T)"
