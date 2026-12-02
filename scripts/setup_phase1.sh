#!/usr/bin/env bash
# Install the project package (editable) and pre-download the RM backbone.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="$HOME/venvs/cmva"
"$VENV/bin/uv" pip install --no-cache --python "$VENV/bin/python" -e .
"$VENV/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("microsoft/deberta-v3-base", allow_patterns=["*.json", "*.model", "*.safetensors", "*.bin"])
print("downloaded to", p)
EOF
du -sh "$HOME/.cache/huggingface/hub/models--microsoft--deberta-v3-base"
