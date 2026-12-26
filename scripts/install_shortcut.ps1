<#
.SYNOPSIS
    Create the Shadow AI Studio Windows Desktop shortcut and optional login autostart.
.DESCRIPTION
    Generates desktop\shadow_studio.ico (if not already present) using PySide6 QPainter
    with the Shadow Translator dark slate/purple theme, creates "Shadow AI Studio.lnk"
    on the current user's Desktop pointing to .venv\Scripts\pythonw.exe scripts\launch_studio.pyw,
    and optionally enables or disables Windows login autostart (disabled by default).
.EXAMPLE
    .\scripts\install_shortcut.ps1
    .\scripts\install_shortcut.ps1 -EnableAutoStart
    .\scripts\install_shortcut.ps1 -DisableAutoStart
#>
param(
    [switch]$EnableAutoStart,
    [switch]$DisableAutoStart
)

$ErrorActionPreference = 'Stop'

if ($EnableAutoStart -and $DisableAutoStart) {
    throw "Specify either -EnableAutoStart or -DisableAutoStart, not both."
}

$ProjectRoot = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$PythonExe   = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$PythonwExe  = Join-Path $ProjectRoot '.venv\Scripts\pythonw.exe'
$LauncherPyw = Join-Path $ProjectRoot 'scripts\launch_studio.pyw'
$IconPath    = Join-Path $ProjectRoot 'desktop\shadow_studio.ico'

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at '$PythonExe'. Create .venv first."
}
if (-not (Test-Path $PythonwExe)) {
    throw "Virtual environment pythonw.exe not found at '$PythonwExe'."
}
if (-not (Test-Path $LauncherPyw)) {
    throw "Launcher script not found at '$LauncherPyw'."
}

# 1. Generate desktop\shadow_studio.ico using PySide6 QPainter if not present
if (-not (Test-Path $IconPath)) {
    Write-Host "Generating Shadow AI Studio icon at $IconPath ..."
    $iconScript = @'
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPen

out_path = Path(sys.argv[1])
app = QGuiApplication.instance() or QGuiApplication([])

size = 256
image = QImage(size, size, QImage.Format.Format_ARGB32)
image.fill(Qt.GlobalColor.transparent)

painter = QPainter(image)
painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

# Dark slate rounded square (#1a1d23) with purple border (#6947d6)
rect = QRectF(12, 12, size - 24, size - 24)
painter.setBrush(QColor("#1a1d23"))
painter.setPen(QPen(QColor("#6947d6"), 10))
painter.drawRoundedRect(rect, 48, 48)

# Inner subtle purple accent badge
inner = QRectF(36, 36, size - 72, size - 72)
grad = QLinearGradient(inner.topLeft(), inner.bottomRight())
grad.setColorAt(0.0, QColor("#6947d6"))
grad.setColorAt(1.0, QColor("#a78bfa"))
painter.setBrush(grad)
painter.setPen(Qt.PenStyle.NoPen)
painter.drawRoundedRect(inner, 36, 36)

# Bold "S" emblem
font = QFont("Segoe UI", 124, QFont.Weight.Bold)
painter.setFont(font)
painter.setPen(QColor("#ffffff"))
painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, "S")
painter.end()

# Encode as PNG-backed Windows .ico (supported natively on Windows Vista+)
buf = QBuffer()
buf.open(QIODevice.OpenModeFlag.WriteOnly)
image.save(buf, "PNG")
png_bytes = bytes(buf.data())
buf.close()

ico_header = struct.pack("<HHH", 0, 1, 1)
ico_entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png_bytes), 22)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_bytes(ico_header + ico_entry + png_bytes)
print(f"Icon written: {out_path} ({len(png_bytes)} bytes PNG)")
'@
    $iconScript | & $PythonExe - $IconPath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate icon at '$IconPath' (exit code $LASTEXITCODE)."
    }
}

# 2. Create Desktop shortcut "Shadow AI Studio.lnk"
$DesktopDir   = [Environment]::GetFolderPath('Desktop')
$ShortcutPath = Join-Path $DesktopDir 'Shadow AI Studio.lnk'

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath       = $PythonwExe
$Shortcut.Arguments        = 'scripts\launch_studio.pyw'
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description      = 'Shadow AI Studio — Local AI Training & Inference Studio'
if (Test-Path $IconPath) {
    $Shortcut.IconLocation = "$IconPath,0"
}
$Shortcut.Save()

Write-Host "Desktop shortcut created: $ShortcutPath"
Write-Host "  Target: $PythonwExe scripts\launch_studio.pyw"
Write-Host "  WorkDir: $ProjectRoot"

# 3. Optional Windows login autostart (disabled by default)
if ($EnableAutoStart) {
    & $PythonExe -c "from desktop.launcher import set_windows_autostart; ok = set_windows_autostart(True); raise SystemExit(0 if ok else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to enable Windows login autostart."
    }
    Write-Host "Windows login autostart ENABLED (HKCU\Software\Microsoft\Windows\CurrentVersion\Run\ShadowAIStudio)."
} elseif ($DisableAutoStart) {
    & $PythonExe -c "from desktop.launcher import set_windows_autostart; ok = set_windows_autostart(False); raise SystemExit(0 if ok else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to disable Windows login autostart."
    }
    Write-Host "Windows login autostart DISABLED."
}
