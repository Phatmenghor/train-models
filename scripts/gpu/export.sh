#!/usr/bin/env bash
# Pack the trained model of a run (not its optimizer checkpoints) into one archive with checksums.
# Usage: export.sh <run-name> [output-folder]
set -euo pipefail
: "${SHADOW_DATA:?Set SHADOW_DATA to the data folder}"
run=$1 out=${2:-$SHADOW_DATA/outputs}
dir="$SHADOW_DATA/checkpoints/$run"
model=$(ls -d "$dir"/model* "$dir"/output 2>/dev/null | sort -V | tail -n 1) || true
[[ -n $model ]] || { echo "Run $run has no exported model (did training complete?)" >&2; exit 1; }
mkdir -p "$out"
archive="$out/$run-model.tar.gz"
[[ ! -e $archive ]] || archive="$out/$run-model-$(date +%Y%m%d%H%M%S).tar.gz"
tar -czf "$archive" --exclude='checkpoint-*' -C "$dir" "$(basename "$model")" \
    $(cd "$dir" && ls report.json config.json recipe_config.json 2>/dev/null)
sha256sum "$archive" | tee "$archive.sha256"
