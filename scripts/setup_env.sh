#!/usr/bin/env bash
# Create .venv with the exact versions AiiStream Q4 was validated with:
#   mlx 0.32.3, and mlx-lm main 3c5fda5c + patches/mlx-lm-qwen4.patch (the checkpoint and
#   config changes of ml-explore/mlx-lm PR #2140 "Add Qwen4 MoE"; the Qwen4 model code
#   itself is already in mlx-lm main). The patched tree is built in third_party/ (not in git).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$ROOT"
"$PY" -m venv .venv
.venv/bin/pip install --quiet "mlx==0.32.3" "huggingface_hub>=1.0"
mkdir -p third_party
if [ ! -d third_party/mlx-lm/.git ]; then
  git clone --quiet https://github.com/ml-explore/mlx-lm.git third_party/mlx-lm
fi
cd third_party/mlx-lm
git checkout --quiet 3c5fda5c
git checkout --quiet -- .
git apply "$ROOT/patches/mlx-lm-qwen4.patch"
cd "$ROOT"
.venv/bin/pip install --quiet ./third_party/mlx-lm
.venv/bin/python -c "import mlx.core as mx, mlx_lm; from mlx_lm.models import qwen4_exp; print('ready: mlx', mx.__version__, '/ mlx-lm', mlx_lm.__version__, '(3c5fda5c + Qwen4 patch)')"
