# macOS Status (Apple Silicon M1 Pro)

Shadow AI Studio · 2026-12-26 · macOS ARM64 verification (separate from Windows evidence in [PROJECT_STATUS.md](PROJECT_STATUS.md))

## Environment Summary

| Item | Measured macOS Value |
| --- | --- |
| Host OS | macOS 26.5.1 (Darwin 25.5.0, `arm64`) |
| Hardware | MacBook Pro M1 Pro · 8 CPU cores · 14 GPU cores · 16 GiB unified memory |
| Host Python | Native ARM64 Python 3.12.13 (`.venv`), PySide6 6.12.1 |
| Host FFmpeg | Homebrew FFmpeg 9.1 (`arm64`, VideoToolbox/AudioToolbox enabled) |
| Docker Desktop | Docker 28.3.2 (`linux/arm64`, 8 vCPU, ~7.65 GiB VM RAM) |
| Active Compose Project | `shadow-ai-studio-macos-preview` (isolated preview; `shadow-ai-studio_db` untouched for Windows restore) |
| Profile / Worker Limit | `SHADOW_PROFILE=lite`, `SHADOW_WORKER_MEMORY=5g`, 1 worker (`worker` only; `worker-gpu` rejected on Darwin) |
| Free Disk Space | ~46 GiB available after Docker images and all 8 verified models |

## Docker Images & Live Service Health

| Image / Service | Architecture | Size / Footprint | Status |
| --- | --- | --- | --- |
| `shadow-ai-studio:runtime` (`api`) | `linux/arm64` | 931 MB · 53.95 MiB / 1 GiB RAM | Running & healthy (`127.0.0.1:8600`) |
| `shadow-ai-studio:training` (`worker`) | `linux/arm64` | 2.93 GB · 1.054 GiB / 5 GiB RAM | Running (`worker_alive: true`, `offline_inference: true`) |
| `shadow-ai-studio:test` | `linux/arm64` | Built with ARM64 `PySide6-Essentials==6.8.0.2` fix | Verified offline (`network_mode: none`) |

## Verified Models (8 / 8 Passed SHA-256)

All 8 target models were downloaded into `data/macos-preview/models/` and passed `shadow models verify` (`ok: true`, `bad: []`):

| Model | Revision | Files | Disk Usage | Checksum |
| --- | --- | --- | --- | --- |
| `asr-whisper-small` | `536b0662742c` | 7 | 475 MiB | Pass |
| `mt-nllb-600m` | `302d78f00e6f` | 10 | 632 MiB | Pass |
| `tts-mms-khm` | `d10bc04c9720` | 6 | 139 MiB | Pass |
| `spk-diarization` | `pyannote3-ca` | 2 | 33 MiB | Pass |
| `sep-spleeter` | `spleeter-int` | 3 | 58 MiB | Pass |
| `tts-khm-female-vits` | `c6fde511a839` | 3 | 109 MiB | Pass |
| `tts-khm-male-vits` | `825c36a81ea9` | 7 | 139 MiB | Pass |
| `mt-hymt2-1.8b-gguf` | `6c541cd9ceb0` | 3 | 1.1 GiB | Pass |

Total model storage on macOS preview: **~2.68 GiB**.

## Verification Summary (macOS vs Windows)

| Check | Windows Handover (`ad46f69`) | macOS ARM64 (Measured) |
| --- | --- | --- |
| Automated regression suite (`pytest`) | 163 passed in 179.44 s (Docker x86_64) | **191 passed** in 93.74 s (Docker ARM64 offline) · **191 passed** in 70.27 s (native macOS `.venv`) |
| Strict Dashboard Readiness (`shadow-movie-review.patch`) | 27/32 (pre-patch, warnings not gated) | **23/32 (72%, 0 pending, 0 failed)** · **5 requires_review** (4 movie renders with surfaced timing/acceleration warnings + 1 human review) · **4 blocked** (commercial rights) |
| Real Movie Testing (30s / 2m / 5m / 15m) | 4/4 on Windows | **4/4 rendered & full-duration media-verified** (`automated_media_check` unmuted passed on 5m & 15m; 5m `0` delayed / `0` overruns; 15m `63→27` delayed, max `5.57s→1.44s`; all originals preserved) |
| Local LoRA Training Smoke Test | 2 steps, 288 tensors updated | **Verified on M1 Pro** (`mt-m2m100-418m-base` + `smoke-zh-km/v1`, 2 steps, interrupt/resume at 1, 288 tensors updated, loss 4.046→4.039, export reloaded in 69.18 s) |
| Exported Artifacts | 5 component ZIPs + lite bundle | **5/5 component ZIPs + `shadow-bundle-lite.zip` (1.23 GiB) + `tts-mms-khm-onnx/model.onnx` (114.3 MB)** |
| Public Datasets | 8 Windows dataset versions | `ntrex128-zh-km/v1` (1,996 test, CC-BY-SA-4.0) + `smoke-zh-km/v1` (65 train / 12 val / 10 test, ALT CC-BY-4.0) |
| Strict offline inference (`--network none`) | Verified | Verified (`mt-nllb-600m` + `tts-mms-khm` in ARM64 Docker) |
| End-to-end movie dubbing (`mode=full`) | Verified on 15m/2m Spring clips | Verified on 12s `macos-preview.mp4` (`15.09 s` full render, `4.04 s` selective line regen, original preserved) |
| Playback & Review UI (`verify_playback` / `verify_movie_ui`) | Verified on Windows | Verified on native macOS PySide6 Multimedia (5/5 tracks, zero errors; dual-voice UI workflow passed) |
| Pause / Resume / Cancel / Heartbeat | Verified | Verified live on ARM64 Docker worker (`paused -> completed`, `cancelled`, healthy heartbeat) |
| Native Desktop Launcher | Windows launcher | Installed `~/Applications/Shadow AI Studio.app`; launched silently and left running for review |
| Windows Private Data Restoration | 39 completed, 4 cancelled, 2 failed, 83 drafts, 8 datasets | **Awaiting transfer** of `~/Shadow-Migration-20261226/` (see [MACOS_MIGRATION_REPORT.md](MACOS_MIGRATION_REPORT.md)) |
