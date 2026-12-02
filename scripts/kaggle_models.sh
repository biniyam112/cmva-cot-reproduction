#!/usr/bin/env bash
# Upload RM + judge checkpoints as the PRIVATE Kaggle dataset "cmva-models" WITHOUT building a local archive
# (C: has ~4.5 GB free): a flat staging dir of hard links (no extra disk) on the WSL filesystem, uploaded file by file.
# Flat names: <checkpoint>__<file>; the Kaggle job rebuilds the directories.
set -euo pipefail
K="$HOME/venvs/cmva/bin/kaggle"; S="$HOME/kaggle_stage/cmva-models"
rm -rf "$S"; mkdir -p "$S"
n=0
for d in "$HOME"/cmva/ckpt/phase1a/rm_{care,fairness,loyalty,authority,sanctity}_A_s{0,1,2,3,4,10,11,12,13,14,20,21,22,23,24} \
         "$HOME"/cmva/ckpt/judge/judge_*_B_s5[0-4]; do
    [ -d "$d" ] || continue
    for f in "$d"/*; do ln "$f" "$S/$(basename "$d")__$(basename "$f")"; n=$((n+1)); done
done
echo "staged $n files ($(du -sh --apparent-size "$S" | cut -f1) apparent; hard links, no extra disk)"
ls "$S" | sed 's/__.*//' | sort -u | tr '\n' ' '; echo
cat > "$S/dataset-metadata.json" <<'EOF'
{"title": "cmva-models", "id": "biniyamzergaws/cmva-models", "licenses": [{"name": "other"}]}
EOF
"$K" datasets create -p "$S" --dir-mode skip 2>&1 | grep -vE '^\s*[0-9]+%' | tail -25
