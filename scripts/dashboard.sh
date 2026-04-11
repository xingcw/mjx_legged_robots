#!/bin/bash
# Start the Go2 training visualization dashboard
# Usage: bash scripts/dashboard.sh [--port PORT] [--videos-dir DIR]
#
# Then SSH tunnel from your local machine:
#   ssh -L 8501:localhost:8501 <tpu-vm>
# Open http://localhost:8501 in your browser.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

unset VIRTUAL_ENV
export PYTHONUNBUFFERED=1

uv run --extra dashboard python -m dashboard.server "$@"
