#!/usr/bin/env bash
# Build and upload the PRIVATE Kaggle dataset "cmva-bundle": project code + the processed inputs Phase 3 needs.
# Usage: kaggle_bundle.sh create|update "<version note>"
set -euo pipefail
cd "$(dirname "$0")/.."
K="$HOME/venvs/cmva/bin/kaggle"; B=kaggle/bundle
rm -rf "$B"; mkdir -p "$B"
tar --exclude='__pycache__' --exclude='*.egg-info' -czf "$B/cmva_bundle.tar.gz" \
    pyproject.toml src data/processed/mic.parquet data/generated/agents_bon_n8_r0.parquet \
    data/generated/pool_qwen3-0.6b_n8/meta.json data/generated/pool_qwen3-0.6b_n8/chunk_*.parquet \
    data/generated/llm_judge_pairs.parquet
cat > "$B/dataset-metadata.json" <<'EOF'
{"title": "cmva-bundle", "id": "biniyamzergaws/cmva-bundle", "licenses": [{"name": "other"}]}
EOF
ls -l "$B"; tar -tzf "$B/cmva_bundle.tar.gz" | grep -v '/$' | wc -l
if [ "${1:-create}" = create ]; then
    "$K" datasets create -p "$B"            # private unless --public is given
else
    "$K" datasets version -p "$B" -m "${2:-update}"
fi
