#!/usr/bin/env bash
# Environment setup inside WSL2 Ubuntu 24.04 (run as the regular user).
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/Users/user/Documents/Projects/NLP_CMVA/scripts/setup_wsl.sh
# Prereqs (as root): apt-get install build-essential python3-dev python3-venv python3-pip git
set -euo pipefail

VENV="${VENV:-$HOME/venvs/cmva}"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip uv

UV="$VENV/bin/uv"
# --no-cache: the uv wheel cache would duplicate several GB of CUDA wheels on a tight disk.
"$UV" pip install --no-cache --python "$VENV/bin/python" vllm

"$VENV/bin/python" - <<'EOF'
import torch, vllm
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| vllm", vllm.__version__)
print("cuda available:", torch.cuda.is_available())
EOF
