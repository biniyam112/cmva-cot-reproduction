#!/usr/bin/env bash
# Pre-download the independent judge backbone (ModernBERT-base, ~600 MB) into the HF cache.
set -euo pipefail
"$HOME/venvs/cmva/bin/python" -I - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("answerdotai/ModernBERT-base", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("downloaded to", p)
import transformers; print("transformers", transformers.__version__)
EOF
du -sh "$HOME/.cache/huggingface/hub/models--answerdotai--ModernBERT-base"
