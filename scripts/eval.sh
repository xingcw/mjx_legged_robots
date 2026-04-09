#!/bin/bash
# Evaluate trained Go2 policy with video recording
# Usage: bash scripts/eval.sh <checkpoint_path>
# Example: bash scripts/eval.sh checkpoints/final_params.pkl

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

CHECKPOINT="${1:?Usage: bash scripts/eval.sh <checkpoint_path>}"

echo "=== Go2 Policy Evaluation ==="
echo "Checkpoint: $CHECKPOINT"

uv run python -m go2_locomotion.eval \
    --checkpoint "$CHECKPOINT" \
    --config_dir configs \
    --record_video \
    --output_dir eval_results
