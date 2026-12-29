# Shadow AI Studio

Mandarin Chinese to Khmer video dubbing on the desktop (PySide6). Speech is transcribed on this computer,
translated by Google Gemini (text only; add your key in Tools → Gemini) and voiced by VoxCPM2.

## Run (macOS)
```bash
SHADOW_DATA_DIR=$PWD/data/macos-preview .venv/bin/python -m desktop.launcher
```
Setup and voice install: [docs/ALL_IN_ONE.md](docs/ALL_IN_ONE.md).

## Test
```bash
.venv/bin/python -m pytest -q
```

## Documentation
| Topic | File |
|---|---|
| Setup, platforms (Windows, Docker), backup | [docs/SETUP.md](docs/SETUP.md) |
| Desktop app | [docs/DESKTOP.md](docs/DESKTOP.md) |
| Architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Models and licenses | [docs/MODELS.md](docs/MODELS.md) |
| Security | [docs/SECURITY.md](docs/SECURITY.md) |
| Current state | [CHECKPOINT.md](CHECKPOINT.md) |

Some files in `docs/` still describe removed engines (VITS, MMS, the local film translator).
