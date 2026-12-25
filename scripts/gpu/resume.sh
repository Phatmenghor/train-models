#!/usr/bin/env bash
# Resuming is the same command as training; this name exists for clarity.
exec "$(dirname "$0")/train.sh" "$@"
