#!/usr/bin/env bash
# Pre-download Qwen3-1.7B (~4 GB) for Phase 1c.
set -euo pipefail
"$HOME/venvs/cmva/bin/python" -I - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen3-1.7B", allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
print("downloaded to", p)
EOF
du -shL "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B"
