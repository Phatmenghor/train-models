# Setup and operation

## Requirements
| | Minimum used in testing |
|---|---|
| OS | Windows 11 + Docker Desktop (WSL2 backend) |
| CPU / RAM | 4-core i7-1165G7, 16 GB host, about 8 GB given to Docker |
| Disk | about 15 GB for images, plus 3 GB for the default models |
| GPU | none (CPU only) |

Host software: Docker, the GPU driver if any, and, only for the desktop window, Python with
PySide6 (installed into `.venv` by `shadow.ps1 ui`).

## Commands
`scripts\shadow.ps1 <command>` (Windows) or `scripts/shadow.sh <command>` (Linux, macOS):

| Command | What it does |
|---|---|
| setup | create `.env` and build images |
| start / stop / restart | run or stop the api and worker |
| health | container status and `/health` |
| test | run the test suite in a container without network |
| cli ... | `python -m shadow.cli` inside the worker |
| backup | zip the database, datasets, checkpoints and reports into `data/backups/` |
| restore <file> | restore missing files; never overwrites existing ones |
| clean | remove this project's dangling images only |
| ui | start the desktop app |

Nothing deletes models, datasets, checkpoints or outputs. `docker compose down -v` would delete
the database volume; the scripts never pass `-v`.

## Platforms
- **Linux NVIDIA:** install the NVIDIA Container Toolkit, then `GPU=1 scripts/shadow.sh setup`.
- **Windows NVIDIA:** Docker Desktop with WSL2 GPU support, then `.\scripts\shadow.ps1 setup -Gpu`.
- **macOS:** CPU containers only; Docker cannot use Metal.
- **GPU and non-Windows paths have not been run.**

## Settings (`.env`)
`SHADOW_PROFILE` (ultralite, lite, standard, professional), `SHADOW_WORKER_MEMORY` (default 5g),
`SHADOW_DATA_DIR`, `SHADOW_API_TOKEN`, `SHADOW_OFFLINE=1` (no Hugging Face access),
`APT_MIRROR` (faster Debian mirror for builds).

## Offline use
Download the models once, then set `SHADOW_OFFLINE=1`. Inference loads local files only.

## Troubleshooting
| Symptom | Cause and fix |
|---|---|
| Build crawls at the `apt-get` step | Slow mirror. Set `APT_MIRROR`. |
| `THESE PACKAGES DO NOT MATCH THE HASHES` | Damaged download. The build retries; run it again if it still fails. |
| Very slow model downloads | `python scripts/fetch_weights.py <id>` (resumable curl), then `models download <id>`. |
| Job stays "queued" | The worker is not running: `shadow.ps1 health`, `shadow.ps1 logs worker`. |
| Worker restarts during a job | Out of memory. Use the `lite` profile or raise `SHADOW_WORKER_MEMORY`. |
| `CERTIFICATE_VERIFY_FAILED` | Something on the network is intercepting TLS. Do not disable verification; check antivirus/proxy. |
| Git Bash turns `/data/...` into `D:/...` | `export MSYS_NO_PATHCONV=1`, or use PowerShell. |
