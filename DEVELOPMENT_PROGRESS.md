# Development Progress

Shadow AI Studio · 2026-12-26 · macOS Apple Silicon M1 Pro Milestone Log

- **Windows Handover Baseline (`ad46f69`)**: 163/163 Docker x86_64 tests passed, 13 verified models, 39 completed / 4 cancelled / 2 failed / 0 active jobs, 83 Khmer editorial drafts, 8 dataset versions, GTX 1660 SUPER CUDA benchmarks.
- **macOS Migration Milestone 1 (`6970273`)**:
  - Built native `linux/arm64` Docker images (`runtime` 931 MB, `training` 2.93 GB, `test` with `aarch64` `PySide6-Essentials==6.8.0.2`).
  - Downloaded & SHA-256 verified all 8 required models (~2.68 GiB).
  - Installed `llama-cpp-python 0.3.38` Apple Metal wheel in `.venv` and benchmarked all 8 models across ARM64 Docker CPU, native macOS CPU, PyTorch MPS, ONNX CoreML, and Apple Metal.
  - Installed `~/Applications/Shadow AI Studio.app`, verified 5-track playback, dual-voice UI workflow, end-to-end 12 s MP4 dubbing (`15.09 s`), selective line regeneration (`4.04 s`), pause/resume/cancel, and strict `--network none` offline inference.
- **macOS Migration Milestone 2 (Antigravity + OpenAI Codex CLI Collaboration)**:
  - Connected `codex-cli 0.179.0` for independent architecture & dashboard progress audit.
  - Resolved confirmed runtime, sanitization, GPU reconciliation, and dashboard refresh bugs.
  - Imported & validated public `ntrex128-zh-km/v1` (1,996 test lines, CC-BY-SA-4.0) and ran paired NTREX-30 evaluation (`mt-hymt2-1.8b-gguf` Apple Metal `chrF 38.44` vs `mt-nllb-600m` CPU INT8 `chrF 36.82`).
  - Exported `tts-mms-khm` ONNX (`114.3 MB`), all 5 component packages, and `shadow-bundle-lite.zip` (`1.23 GiB`).
  - Added atomic evidence persistence (`scripts/record_evidence.py`) and updated live macOS preview dashboard readiness from `31% (10/32)` to **`69% (22/32)`** with zero fabricated items.
  - Verified **186/186 tests passed** natively on macOS (67.86 s) and **186/186 tests passed** offline in ARM64 Docker (92.65 s).
