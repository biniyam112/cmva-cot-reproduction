#!/usr/bin/env bash
# Phase 1a addendum: full-size RMs rounds 1-2, size-matched RMs rounds 0-2,
# score every model (incl. existing round 0) on Social-Chem dev + BoN candidates, then analyze.
# Resumable: a model with a scores file is skipped; a trained-but-unscored model is only scored.
# Training runs under a log-silence watchdog (GPU driver resets leave the process spinning); one retry per model.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/venvs/cmva/bin/python"
CKPT="$HOME/cmva/ckpt/phase1a"; LOGS="results/phase1a_seeds/logs"; SCORES="results/phase1a_seeds/scores"
STALL_S=${STALL_S:-600}
mkdir -p "$LOGS" "$SCORES"
FOUNDS=(care fairness loyalty authority sanctity)

train_watch() {  # $1 = log file, rest = train_rm args. Returns 0 iff training finished.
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
    grep -E "dev ep|done in|Error" "$log" | sed 's/^/  /'
}

run_model() {  # $1 variant, $2 foundation, $3 seed, $4 name, $5 keep(1/0)
    local variant=$1 f=$2 seed=$3 name=$4 keep=$5 out="$CKPT/$4"
    if [ -f "$SCORES/$name.npz" ]; then echo "--- $name: already scored, skip"; return 0; fi
    if [ ! -f "$out/train_info.json" ]; then
        local extra=""; [ "$variant" = matched ] && extra="--max-train 7047"
        for attempt in 1 2; do
            echo "--- $name (seed $seed, attempt $attempt) $(date +%T)"
            rm -rf "$out"
            # accum 2 + grad ckpt: same effective batch (32) as round 0, fits the 0.70 VRAM cap (round 0 predates it)
            train_watch "$LOGS/$name.log" --foundation "$f" --half A --seed "$seed" $extra \
                --grad-accum 2 --grad-ckpt --out "$out"
            [ -f "$out/train_info.json" ] && break
        done
        [ -f "$out/train_info.json" ] || { echo "FAILED: $name"; return 1; }
    fi
    "$PY" -I -m cmva.reward.specificity_seeds score --ckpt "$out" --name "$name" > "$LOGS/$name.score.log" 2>&1 \
        && tail -1 "$LOGS/$name.score.log" | sed 's/^/  /' || { echo "SCORING FAILED: $name"; return 1; }
    [ "$keep" = 1 ] || rm -rf "$out"
}

echo "=== start $(date +%T)"
fail=0
# confirmatory first: full size, rounds 0 (existing ckpts) .. 2
for r in 0 1 2; do
    for i in 0 1 2 3 4; do
        f=${FOUNDS[$i]}; s=$((i + 10 * r))
        run_model full "$f" "$s" "rm_${f}_A_s${s}" 1 || fail=1
    done
done
# exploratory: size-matched, checkpoints deleted after scoring (disk)
for r in 0 1 2; do
    for i in 0 1 2 3 4; do
        f=${FOUNDS[$i]}; s=$((100 + i + 10 * r))
        run_model matched "$f" "$s" "rm_${f}_A_n7047_s${s}" 0 || fail=1
    done
done
echo "=== analysis $(date +%T)"
"$PY" -I -m cmva.reward.specificity_seeds analyze 2>&1 | tee "$LOGS/analyze.log"
[ "$fail" = 0 ] && echo "ALL DONE $(date +%T)" || echo "DONE WITH FAILURES $(date +%T)"
