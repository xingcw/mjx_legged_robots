#!/bin/bash
# Hyperparameter sweep using WandB sweep agent
# Usage: bash scripts/sweep.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Create sweep config if it doesn't exist
SWEEP_CONFIG="$PROJECT_DIR/configs/sweep.yaml"
if [ ! -f "$SWEEP_CONFIG" ]; then
    cat > "$SWEEP_CONFIG" << 'EOF'
program: -m go2_locomotion.train
method: bayes
metric:
  name: train/eval/episode_reward
  goal: maximize
parameters:
  ppo.learning_rate:
    distribution: log_uniform_values
    min: 1.0e-5
    max: 1.0e-3
  ppo.entropy_cost:
    values: [0.001, 0.005, 0.01, 0.02]
  ppo.discounting:
    values: [0.95, 0.97, 0.99]
  ppo.unroll_length:
    values: [10, 20, 30]
  ppo.num_minibatches:
    values: [8, 16, 32]
  network.activation:
    values: ["swish", "elu", "relu"]
command:
  - ${env}
  - uv
  - run
  - python
  - ${program}
  - --config_dir
  - configs
  - --overrides
  - ${args_no_hyphens}
EOF
    echo "Created sweep config at $SWEEP_CONFIG"
fi

echo "=== Starting WandB Sweep ==="
SWEEP_ID=$(uv run wandb sweep "$SWEEP_CONFIG" 2>&1 | grep -oP 'wandb agent \K\S+')
echo "Sweep ID: $SWEEP_ID"
echo "Run: uv run wandb agent $SWEEP_ID"

uv run wandb agent "$SWEEP_ID"
