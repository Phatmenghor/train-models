#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export GPU=0
sh scripts/shadow.sh start
exec sh scripts/shadow.sh ui
