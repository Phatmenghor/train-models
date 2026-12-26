#!/bin/sh
# Install a local Finder launcher for this checkout.
set -eu
root=$(CDPATH='' cd -- "$(dirname "$0")/.." && pwd)
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "The macOS launcher requires Apple Silicon and a native ARM64 shell." >&2
    exit 1
fi

python="$root/.venv/bin/python"
if [ ! -x "$python" ]; then
    python3.12 -m venv "$root/.venv"
fi
"$python" -c 'import platform, sys; sys.exit(sys.version_info[:2] != (3, 12) or platform.machine() != "arm64")' || {
    echo "This checkout requires a native ARM64 Python 3.12 environment in .venv." >&2
    exit 1
}
if ! "$python" -c 'import psutil; from PySide6 import QtMultimedia, QtWidgets' >/dev/null 2>&1; then
    "$python" -m pip install -r "$root/requirements/desktop.txt"
fi

applications="$HOME/Applications"
destination="$applications/Shadow AI Studio.app"
mkdir -p "$applications"
if [ -e "$destination" ] || [ -L "$destination" ]; then
    bundle_id=$(/usr/libexec/PlistBuddy -c 'Print CFBundleIdentifier' "$destination/Contents/Info.plist" 2>/dev/null || :)
    if [ "$bundle_id" != "com.shadowaistudio.desktop" ] || [ -L "$destination" ]; then
        echo "An unrelated app already exists at $destination" >&2
        exit 1
    fi
fi

stage=$(mktemp -d "$applications/.shadow-studio.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Shadow AI Studio.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
printf '%s\n' "$root" > "$app/Contents/Resources/project-root"
sips -s format icns "$root/desktop/shadow_studio.ico" --out "$app/Contents/Resources/ShadowStudio.icns" >/dev/null

cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>com.shadowaistudio.desktop</string>
    <key>CFBundleName</key><string>Shadow AI Studio</string>
    <key>CFBundleDisplayName</key><string>Shadow AI Studio</string>
    <key>CFBundleExecutable</key><string>ShadowStudio</string>
    <key>CFBundleIconFile</key><string>ShadowStudio</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

cat > "$app/Contents/MacOS/ShadowStudio" <<'LAUNCHER'
#!/bin/sh
set -eu
log_dir="$HOME/Library/Logs/Shadow AI Studio"
mkdir -p "$log_dir"
exec >>"$log_dir/launcher.log" 2>&1

export PATH="$HOME/.docker/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/Docker.app/Contents/Resources/bin:$PATH"
IFS= read -r root < "$(dirname "$0")/../Resources/project-root"
cd "$root"
exec "$root/.venv/bin/python" -m desktop.launcher "$@"
LAUNCHER

chmod 755 "$app/Contents/MacOS/ShadowStudio"
/usr/bin/plutil -lint "$app/Contents/Info.plist" >/dev/null
/usr/bin/ditto "$app" "$destination"
printf 'Installed %s\n' "$destination"
