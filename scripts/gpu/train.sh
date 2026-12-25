#!/usr/bin/env bash
# Train, or resume: the same command continues from the newest checkpoint of the run.
# Usage: SHADOW_DATA=/path/to/data scripts/gpu/train.sh config.yaml [--max-runtime-minutes N]
set -euo pipefail
: "${SHADOW_DATA:?Set SHADOW_DATA to the persistent data folder}"
config=$(realpath "$1"); shift
cd "$(dirname "$0")/../.."
python scripts/gpu/env_check.py
mkdir -p "$SHADOW_DATA/logs"
exec python -m shadow.training "$config" "$@" 2>&1 | tee -a "$SHADOW_DATA/logs/train-$(date +%Y%m%d-%H%M%S).log"
