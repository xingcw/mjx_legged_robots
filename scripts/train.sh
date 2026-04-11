#!/bin/bash
# Train Go2 locomotion policy with PPO
# Usage: bash scripts/train.sh [--debug] [overrides...]
# Example: bash scripts/train.sh ppo.learning_rate=1e-4 num_envs=8192
# Example: bash scripts/train.sh --debug

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Unset VIRTUAL_ENV from other projects so uv uses this project's .venv
unset VIRTUAL_ENV

# Disable Python output buffering so prints appear immediately
export PYTHONUNBUFFERED=1

# Use OSMesa for headless MuJoCo rendering (no GPU/display needed)
export MUJOCO_GL=osmesa

# TPU setup (skip if on GPU)
if uv run python -c "import jax; print(jax.devices())" 2>/dev/null | grep -q "TpuDevice"; then
    echo "TPU detected: $(uv run python -c 'import jax; print(jax.device_count())')-core"
    # Use CG solver for best TPU performance
    export MJX_SOLVER=cg
fi

# Parse --debug flag
DEBUG_FLAG=""
OVERRIDES=()
for arg in "$@"; do
    if [[ "$arg" == "--debug" ]]; then
        DEBUG_FLAG="--debug"
    else
        OVERRIDES+=("$arg")
    fi
done

echo "=== Go2 Locomotion PPO Training ==="
if [[ -n "$DEBUG_FLAG" ]]; then
    echo "MODE: DEBUG (reduced settings)"
fi
echo "JAX devices: $(uv run python -c 'import jax; print(jax.devices())')"
echo "Config dir: configs/"
echo "Overrides: ${OVERRIDES[*]:-none}"

uv run python -m go2_locomotion.train \
    --config_dir configs \
    $DEBUG_FLAG \
    --overrides "${OVERRIDES[@]+"${OVERRIDES[@]}"}"
