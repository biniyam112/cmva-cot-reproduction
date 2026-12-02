#!/usr/bin/env bash
# Phase 2: paper-faithful best-of-8 agents. Pool generation (resumable chunks) -> score with 5 round-0 RMs -> select.
# Waits for Phase 1b (single GPU). Each stage runs under a log-silence watchdog and is retried up to 3 times;
# because every stage is resumable, a retry only redoes the unfinished chunk.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"; LOGS="results/phase2/logs"
mkdir -p "$LOGS"
while pgrep -f phase1b_steered.sh > /dev/null; do sleep 30; done
echo "=== start $(date +%T)"

watch_run() {  # $1 = stall seconds, $2 = log, rest = python args
    local stall=$1 log=$2; shift 2
    "$PY" -I "$@" >> "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        sleep 30
        local age=$(( $(date +%s) - $(stat -c %Y "$log") ))
        if [ "$age" -gt "$stall" ]; then
            echo "  STALL: no output for ${age}s at $(date +%T); killing"; pkill -P "$pid"; kill "$pid"
            sleep 10; kill -9 "$pid" 2>/dev/null; pkill -9 -f "cmva.agents" 2>/dev/null
            wait "$pid" 2>/dev/null; return 1
        fi
    done
    wait "$pid"
}

stage() {  # $1 name, $2 stall, rest = python args
    local name=$1 stall=$2; shift 2
    for attempt in 1 2 3; do
        echo "--- $name (attempt $attempt) $(date +%T)"
        if watch_run "$stall" "$LOGS/$name.log" "$@"; then return 0; fi
        echo "  $name attempt $attempt failed"; tail -3 "$LOGS/$name.log" | sed 's/^/    /'
    done
    echo "FAILED: $name"; exit 1
}

stage gen 900 -m cmva.agents.gen_pool --out-dir data/generated/pool_qwen3-0.6b_n8
grep -E "^chunk|questions" "$LOGS/gen.log" | tail -3
stage score 900 -m cmva.agents.bon_select score
grep -E "scored|all chunks" "$LOGS/score.log"
stage select 900 -m cmva.agents.bon_select select
cat results/phase2/agents_summary.md
echo "ALL DONE $(date +%T)"
