# Shadow AI Studio

An offline research, training and evaluation lab for **Mandarin Chinese → Khmer** movie
translation models. It is not a production dubbing application.

Read [docs/TRAINING_READINESS.md](docs/TRAINING_READINESS.md) first: it says what is verified,
what is not, and which models may not be used commercially.

Films are translated by Google Gemini (text only; add your API key in Tools → Gemini) and voiced by VoxCPM2.
On Apple Silicon see [docs/ALL_IN_ONE.md](docs/ALL_IN_ONE.md). Older documents under `docs/` still describe
engines that were removed (VITS, MMS, the local film translator).

## Quick start (Windows)
Needs Docker Desktop (WSL2). The desktop window also needs Python 3.11+ on the host.

```powershell
.\scripts\shadow.ps1 setup          # add -Gpu for NVIDIA CUDA 12.6 worker
.\scripts\shadow.ps1 start          # add -Gpu for NVIDIA GPU profile
.\scripts\shadow.ps1 health
.\scripts\shadow.ps1 gpu-check      # verify PyTorch CUDA computation in Docker
.\scripts\shadow.ps1 cli models download asr-whisper-small spk-diarization sep-spleeter
.\scripts\shadow.ps1 ui             # Shadow Translator-styled PySide6 dark desktop console
```

Linux/macOS: the same commands with `scripts/shadow.sh`. On an NVIDIA Linux or WSL2 host add
`-Gpu` (PowerShell) or `GPU=1` (shell).

## Try it from the command line
Put a video in `data/inputs/`, then:

```powershell
.\scripts\shadow.ps1 cli run movie '{\"input\": \"inputs/clip.mp4\", \"mode\": \"full\", \"profile\": \"standard\"}'
```

Results appear in `data/outputs/<name>-<job id>/`.

## Documentation
| Topic | File |
|---|---|
| Status and training readiness | docs/TRAINING_READINESS.md |
| Setup, platforms, backup, troubleshooting | docs/SETUP.md |
| Architecture | docs/ARCHITECTURE.md |
| Models and licenses | docs/MODELS.md |
| Measured performance | docs/BENCHMARKS.md |
| Continue on another computer | docs/HANDOFF.md |
| Desktop app | docs/DESKTOP.md |
| Datasets / evaluation | docs/DATASETS.md, docs/EVALUATION.md |
| Training, distillation / compression | docs/TRAINING.md, docs/OPTIMIZATION.md |
| Kaggle, Colab, rented GPUs | docs/GPU_PLATFORMS.md |
| Security | docs/SECURITY.md |
| Using an exported model elsewhere | INTEGRATION.md inside each package |
