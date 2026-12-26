# Next Agent Handover

Shadow AI Studio · 2026-12-26 · macOS Apple Silicon M1 Pro handover

## Current macOS State

- **Active preview services**: `shadow-ai-studio-macos-preview` (`api` on `127.0.0.1:8600`, 1 ARM64 CPU `worker` with `5g` memory limit, `SHADOW_PROFILE=lite`, `worker_alive: true`, `offline_inference: true`). No active/queued jobs.
- **Desktop app**: `~/Applications/Shadow AI Studio.app` is installed and running silently against the preview stack (5 s refresh, Apple M1 Pro 14-core GPU and unified memory telemetry active).
- **Verified models on macOS** (`data/macos-preview/models/`, ~2.68 GiB, all 8 SHA-256 verified): `asr-whisper-small`, `mt-nllb-600m`, `tts-mms-khm`, `spk-diarization`, `sep-spleeter`, `tts-khm-female-vits`, `tts-khm-male-vits`, `mt-hymt2-1.8b-gguf`.
- **Tests**: 184/184 passed offline in ARM64 Docker (`sh scripts/shadow.sh test`, 93.64 s) and 184/184 passed natively in `.venv` (66.05 s). Strict `--network none` offline inference, 5-track playback (`scripts/verify_playback.py`), dual-voice UI workflow (`scripts/verify_movie_ui.py`), pause/resume/cancel, and selective line regeneration are all verified on macOS.
- **Apple Silicon acceleration**: Benchmarked in [MACOS_BENCHMARK_RESULTS.md](MACOS_BENCHMARK_RESULTS.md). `mt-hymt2-1.8b-gguf` achieves **5.01 s median (4.79 s warm)** on Apple Metal (33/33 layers, `llama-cpp-python 0.3.38` in `.venv`) — faster than Windows GTX 1660 SUPER CUDA (5.29 s). Use `sh scripts/shadow.sh native-worker` (after stopping the Docker worker) whenever native macOS speed or Apple Metal / MPS offload is needed. Never run two queue consumers concurrently.

## Immediate Next Steps

1. **Restore Windows state when private archives arrive**: Check `~/Shadow-Migration-20261226/` for `SHA256SUMS`, `Shadow-state.zip`, and `Shadow-datasets.zip`. Quit `Shadow AI Studio.app`, stop `shadow-ai-studio-macos-preview`, switch `.env` to `COMPOSE_PROJECT_NAME=shadow-ai-studio` and `SHADOW_DATA_DIR=./data`, and run `python3.12 scripts/restore_windows.py --check && python3.12 scripts/restore_windows.py`. Verify 39 completed, 4 cancelled, 2 failed, 0 active jobs, and 83 Khmer editorial drafts.
2. **Continue movie quality work**: Once Windows `data/outputs/` and `data/jobs/` are copied, audit `9585bd89c66e` (lines 22, 26, 72, 165, 201) and `a1073f22e975` (lines 1, 8, 9, 56) with a Khmer speaker. Regenerate only affected lines and preserve original and edited versions separately.
3. **See detailed reports**: [MACOS_STATUS.md](MACOS_STATUS.md), [MACOS_BENCHMARK_RESULTS.md](MACOS_BENCHMARK_RESULTS.md), [MACOS_MIGRATION_REPORT.md](MACOS_MIGRATION_REPORT.md), [KNOWN_ISSUES.md](KNOWN_ISSUES.md), and [REMAINING_TASKS.md](REMAINING_TASKS.md).
4. **Safety reminders**: Keep private datasets, model weights, SQLite databases, `.env`, movie files, and private editorial drafts outside Git. Avoid `scripts/recovery_report.py` until its Windows paths are updated. Do not start full-scale training without license and speaker consent evidence.
