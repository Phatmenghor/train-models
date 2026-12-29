# Shadow AI Studio

Mandarin Chinese to Khmer video dubbing on the desktop (PySide6). Speech is transcribed on this computer,
translated by Google Gemini (text only; add your key in Tools → Gemini) and voiced by VoxCPM2.

## Run (macOS)
```bash
SHADOW_DATA_DIR=$PWD/data/macos-preview .venv/bin/python -m desktop.launcher
```

## Setup
```bash
python3.12 -m venv .venv && .venv/bin/pip install -c requirements/constraints.txt -r requirements/base.txt -r requirements/api.txt -r requirements/desktop.txt httpx
```
### Install VoxCPM2
On Apple Silicon it runs as a 4-bit MLX model in its own environment (about 2.3 GB of weights):
```bash
python3.12 -m venv data/experiments/voices/venv-mlx && data/experiments/voices/venv-mlx/bin/pip install mlx-audio==0.6.13 soundfile
```
Then open Tools → Models and download `tts-voxcpm2`. For slow links: `python scripts/fetch_weights.py <model-id>`.

Windows and Linux use Docker: `scripts/shadow.ps1` or `scripts/shadow.sh` (`setup`, `start`, `health`, `ui`,
`backup`). This has not been tried since the cleanup.

## Test
```bash
.venv/bin/python -m pytest -q
```

## Folders
| Folder | What is in it |
|---|---|
| `desktop/` | The app window |
| `shadow/` | Pipeline, models, jobs, API |
| `config/` | Model catalog (with each model's license) and training settings |
| `tests/` | Tests |
| `scripts/`, `docker/`, `compose*.yaml` | Launchers, model download, Docker and GPU scripts |
| `requirements/` | Python packages |
| `data/` | Your inputs, models, voices and results (never committed) |

## Rules
- Some models are not licensed for commercial use: check `config/models.yaml` first.
- Only clone a voice you have permission to use.
- Never commit media, models, databases or keys.
