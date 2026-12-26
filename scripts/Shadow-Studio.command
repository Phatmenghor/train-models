#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app="$HOME/Applications/Shadow AI Studio.app"
if [ ! -x "$app/Contents/MacOS/ShadowStudio" ]; then
    sh scripts/install-macos-app.sh
fi
exec /usr/bin/open "$app"
