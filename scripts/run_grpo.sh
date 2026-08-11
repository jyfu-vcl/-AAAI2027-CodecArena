#!/usr/bin/env bash
# Usage: bash scripts/run_grpo.sh [configs/qwen3_vl_8b.yaml|configs/qwen25_vl_7b.yaml]
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/qwen3_vl_8b.yaml}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

accelerate launch \
  --config_file configs/accelerate_8gpu.yaml \
  -m codecarena.train_grpo --config "$CONFIG"
