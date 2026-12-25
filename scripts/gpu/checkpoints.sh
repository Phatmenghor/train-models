#!/usr/bin/env bash
# Copy one training run to or from a machine you name. Plain rsync over SSH; no credentials are stored here.
# Usage: checkpoints.sh upload|download <run-name> <user@host:/folder>
set -euo pipefail
: "${SHADOW_DATA:?Set SHADOW_DATA to the data folder}"
[[ $# -eq 3 ]] || { echo "usage: $0 upload|download <run-name> <user@host:/folder>" >&2; exit 2; }
action=$1 run=$2 target=${3%/}
[[ $run =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "invalid run name" >&2; exit 2; }
local_dir="$SHADOW_DATA/checkpoints/$run"
# No --delete: nothing is ever removed on either side. Partial files are kept for retry.
case $action in
  upload)   rsync -avz --partial --protect-args --exclude='*.tmp' -- "$local_dir/" "$target/$run/" ;;
  download) mkdir -p "$local_dir"; rsync -avz --partial --protect-args -- "$target/$run/" "$local_dir/" ;;
  *) echo "unknown action: $action" >&2; exit 2 ;;
esac
