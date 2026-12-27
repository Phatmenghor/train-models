# Shadow AI Studio

An offline research, training and evaluation lab for **Mandarin Chinese → Khmer** movie
translation models. It is not a production dubbing application.

Read [docs/TRAINING_READINESS.md](docs/TRAINING_READINESS.md) first: it says what is verified,
what is not, and which models may not be used commercially.

**Upgrading:** the default translator is now Hy-MT2. Set `INSTALL_LLM=1` in an existing `.env`,
rebuild, and download `mt-hymt2-1.8b-gguf`.

## Quick start (Windows)
Needs Docker Desktop (WSL2). The desktop window also needs Python 3.11+ on the host.

```powershell
.\scripts\shadow.ps1 setup          # add -Gpu for NVIDIA CUDA 12.6 worker
.\scripts\shadow.ps1 start          # add -Gpu for NVIDIA GPU profile
.\scripts\shadow.ps1 health
.\scripts\shadow.ps1 gpu-check      # verify PyTorch CUDA computation in Docker
.\scripts\shadow.ps1 cli models download asr-whisper-small mt-hymt2-1.8b-gguf tts-mms-khm spk-diarization sep-spleeter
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

## Optional offline VoxPocket voice

Register an existing local copy of `muyleanging/VoxPocket-TTS-Khmer` with the model registry. For a local folder, call
`registry.register_local("tts-khm-voxpocket", Path("/path/to/local/model"), registry.catalog()["tts-khm-voxpocket"])`
with `registry` from `shadow` and `Path` from `pathlib`. Set `SHADOW_VOXCPM_PYTHON` in the worker environment
to the Python executable in a separate environment with `voxcpm==2.0.3` already installed.

Set `"models": {"voice": "tts-khm-voxpocket"}` in the movie job, or use
`"speaker_models": {"S1": "tts-khm-voxpocket"}` to cast one speaker. Set a character's `gender` (`male`, `female`, or `unspecified`)
and `age` (`young`, `adult`, or `older`) in the job's `speakers.json` or through the speaker edit API.
Designed reference WAVs live in the job's `voice_references/` folder. Segment `emotion` values can be
`whisper`, `angry`, `happy`, `surprised`, `sad`, `excited`, `calm`, or `serious`.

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
