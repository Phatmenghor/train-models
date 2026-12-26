# macOS Migration Report

Shadow AI Studio · 2026-12-26 · Handover from Windows (`ad46f697a0df153e500e29a614e629784fb970c0`) to Apple Silicon M1 Pro

## 1. Completed Migration Milestones

1. **ARM64 Docker Images & Dependency Fixes**
   - Built native `linux/arm64` images: `shadow-ai-studio:runtime` (931 MB), `shadow-ai-studio:training` (2.93 GB), and `shadow-ai-studio:test`.
   - Split `requirements/api.txt` out of `requirements/base.txt` so the API container stays lightweight (~54 MiB live RAM).
   - Fixed Linux ARM64 (`aarch64` / Debian bookworm glibc 2.36) `PySide6-Essentials` constraint conflict in `docker/Dockerfile` (`test` stage) so `PySide6-Essentials==6.8.0.2` installs cleanly on ARM64 without disturbing x86_64/macOS pins.
   - Fixed Homebrew FFmpeg 9.1 16 kHz mono AAC mux hang in `tests/test_media_manager.py` (`-b:a 32k`).
   - Enforced `GPU=0` / CPU-only Docker worker on macOS (`scripts/shadow.sh`, `desktop/docker_ctrl.py`) and single-consumer queue locking (`shadow/jobs.py:worker_slot()`).

2. **Apple Silicon Runtime Optimization & Native Worker Option**
   - Added `mps` support to `shadow/components/base.py:resolve_device()` (gated by per-adapter `mps_capable` so CTranslate2 stays on faster CPU INT8).
   - Added automatic Apple Metal GPU offload (`n_gpu_layers=-1`, 33/33 layers) in `shadow/components/llm_translate.py` with `llama-cpp-python 0.3.38` Metal wheel installed in `.venv`.
   - Added Apple GPU & unified memory detection in `shadow/hardware.py` and fixed `vram_total_mb` / `vram_used_mb` assumptions in `shadow/training/config.py` and `shadow/benchmark.py`.
   - Added `compose.native-worker.yaml` and `sh scripts/shadow.sh native-worker` to allow a single native macOS worker (with Apple Metal / MPS access) alongside the Docker API while refusing to run concurrently with a Docker worker.
   - Benchmarked all 8 target models across ARM64 Docker CPU, native macOS CPU, PyTorch MPS, ONNX CoreML, and `llama.cpp` Metal (see [MACOS_BENCHMARK_RESULTS.md](MACOS_BENCHMARK_RESULTS.md)).

3. **Native macOS Desktop Application**
   - Installed `~/Applications/Shadow AI Studio.app` via `scripts/install-macos-app.sh` (native ARM64 Python 3.12 `.venv`, PySide6 6.12.1, no Terminal popup windows).
   - Fixed `desktop/launcher.py` to always pass configured `.env` API URL/token on Darwin, and added `tts-mms-khm` to the voice override dropdown in `desktop/review.py`.
   - Verified real 5-track playback (`verify_playback.py`), real movie UI workflow (`verify_movie_ui.py`), silent Docker Desktop startup, 5-second dashboard refresh, live logs, pause/resume/cancel, and Apple GPU / unified memory telemetry (`desktop/apple_hardware.py`).
   - Left `Shadow AI Studio.app` running for user review.

4. **Full Verification**
   - **184 / 184 tests passed** in 93.64 s inside the offline ARM64 Docker `test` container (`network_mode: none`).
   - **184 / 184 tests passed** in 66.05 s natively in macOS `.venv`.
   - Verified strict `--network none` offline inference (`mt-nllb-600m` + `tts-mms-khm`) in ARM64 Docker.
   - Verified end-to-end 12 s MP4 dubbing (`15.09 s`), editorial Khmer line edit, selective single-line regeneration (`4.04 s`), and non-destructive original preservation (`movie_khmer.mp4` + `movie_khmer (2).mp4`).

## 2. Missing Private Windows Migration Files

Running `python3.12 scripts/restore_windows.py --check` confirmed that `~/Shadow-Migration-20261226/` is not yet present on this Mac. No existing database or Windows output was overwritten; all macOS verification ran in the isolated `shadow-ai-studio-macos-preview` project (`./data/macos-preview`).

To restore the Windows state (39 completed, 4 cancelled, 2 failed, 0 active jobs, 83 Khmer editorial drafts, speaker maps, evaluation reports, and 8 dataset versions), transfer the following files from Windows `C:/developer/Shadow-Migration-20261226/` to `~/Shadow-Migration-20261226/`:

1. **`SHA256SUMS`** (required checksum manifest)
2. **`Shadow-state.zip`** (required: original `shadow.sqlite3`, `inventory.json`, speaker assignments, evaluations, subtitles, and the two editorial JSON files with 18 + 65 = 83 Khmer drafts)
3. **`Shadow-datasets.zip`** (required for the 8 verified dataset versions)
4. **Optional binary assets** (copy only as needed into `./data/`):
   - `data/outputs/spring-in-a-small-town-15min-9585bd89c66e/` and `data/outputs/spring_in_a_small_town_15min_b7b14bce_300s-a1073f22e975/` (plus matching `data/jobs/<id>/` and `data/inputs/test_media/`) to continue auditing the flagged movie lines.
   - `data/checkpoints/recovery-lora/` if resuming the Windows LoRA smoke checkpoint.

Once transferred, stop the preview project, point `.env` at `COMPOSE_PROJECT_NAME=shadow-ai-studio` and `SHADOW_DATA_DIR=./data`, and run:

```sh
python3.12 scripts/restore_windows.py --check
python3.12 scripts/restore_windows.py
```
