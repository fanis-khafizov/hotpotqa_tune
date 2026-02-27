#!/usr/bin/env bash
# Run veRL PPO training on a single H200 GPU.
#
# Usage:
#   bash scripts/run_ppo.sh <gpu_id> [extra_verl_overrides...]
#
# Examples:
#   bash scripts/run_ppo.sh 0
#   bash scripts/run_ppo.sh 3
#   bash scripts/run_ppo.sh 2 trainer.total_epochs=5 data.train_batch_size=64

set -euo pipefail

# ── GPU selection ─────────────────────────────────────────────────────────────
GPU_ID="${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
echo "Using GPU: $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"

# ── Shift so that $@ contains only extra overrides (not the gpu_id) ───────────
shift || true   # safe if no arguments at all

# ── Working directory: repo root (one level up from scripts/) ─────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# ── Sanity check: parquet files must exist ────────────────────────────────────
if [[ ! -f "data/hotpotqa/train.parquet" || ! -f "data/hotpotqa/val.parquet" ]]; then
    echo ""
    echo "ERROR: Parquet files not found. Run data preprocessing first:"
    echo "  python scripts/prepare_data.py --save_dir data/hotpotqa"
    echo ""
    exit 1
fi

# ── WandB: set your API key if not already in environment ─────────────────────
# export WANDB_API_KEY="your_key_here"
# export WANDB_PROJECT="verl_hotpotqa"   # optional, overrides config

# ── Launch veRL PPO ────────────────────────────────────────────────────────────
echo "Starting veRL PPO training..."
echo "Config : configs/ppo_hotpotqa.yaml"
echo "Overrides: $*"
echo ""

python -m verl.trainer.main_ppo \
    --config-path "${REPO_ROOT}/configs" \
    --config-name ppo_hotpotqa \
    "$@"
