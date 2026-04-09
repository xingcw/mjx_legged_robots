#!/bin/bash
# Train Go2 locomotion policy with PPO
# Usage: bash scripts/train.sh [overrides...]
# Example: bash scripts/train.sh ppo.learning_rate=1e-4 num_envs=8192

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# TPU setup (skip if on GPU)
if uv run python -c "import jax; print(jax.devices())" 2>/dev/null | grep -q "TpuDevice"; then
    echo "TPU detected: $(uv run python -c 'import jax; print(jax.device_count())')-core"
    # Use CG solver for best TPU performance
    export MJX_SOLVER=cg
fi

echo "=== Go2 Locomotion PPO Training ==="
echo "JAX devices: $(uv run python -c 'import jax; print(jax.devices())')"
echo "Config dir: configs/"
echo "Overrides: $*"

uv run python -m go2_locomotion.train \
    --config_dir configs \
    --overrides "$@"
