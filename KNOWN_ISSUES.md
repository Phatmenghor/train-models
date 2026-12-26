# Known Issues

> **Correction (2026-12-26):** earlier movie timing figures were measured on wrong ASR timestamps. See [reports/final/TIMING_AND_QUALITY_2026-12-26.md](reports/final/TIMING_AND_QUALITY_2026-12-26.md).

Shadow AI Studio · 2026-12-26 · Windows evidence + macOS ARM64 verification

Human review is required for names, pronouns, emotion, residual Mandarin, omissions, pacing and speaker identity. Current Windows source footage ends at 903.736 s. No licensed longer or modern narrative film was verified. Use Import Modern Movie with authorized media. Commercial readiness and full training remain unapproved pending rights/consent evidence.

## Open Windows movie review items (awaiting private archive transfer on macOS)

- Job `9585bd89c66e`, edited version: line 165 starts early and overruns by 255 ms within a pause; line 201 has a `number_lost` flag; listen to Khmer name pronunciation on lines 22, 26, and 72 (original silence on those lines escaped the automated missing-speech count).
- Clip `a1073f22e975`: overruns on lines 8 and 56; line 9 starts 316 ms late; inspect line 1 for non-Khmer text on both short experiments. The six-track player check preceded the edits. No final listening sign-off exists.
- Private migration files (`~/Shadow-Migration-20261226/SHA256SUMS`, `Shadow-state.zip`, `Shadow-datasets.zip`) have not been transferred to this Mac yet, so the restored Windows database and movie outputs are not yet present locally.

## Verified macOS Apple Silicon notes & limits

- **ONNX CoreML EP (`tts-khm-female-vits`)**: `CoreMLExecutionProvider` fails `MLModel` compilation (`error code: -14` on dynamic shape `{0}`; only 657/2906 nodes supported). Keep `tts-khm-female-vits` on `CPUExecutionProvider` (0.515 s warm).
- **CTranslate2 MPS (`asr-whisper-small`, `mt-nllb-600m`)**: On M1 Pro, CTranslate2 MPS is slower than CPU INT8 (1.5×–2.8× slower). Automatic selection keeps CTranslate2 adapters on CPU INT8 (`int8_float32`).
- **Docker Linux ARM64 `test` image**: Debian bookworm ARM64 (glibc 2.36) installs `PySide6-Essentials==6.8.0.2` (instead of x86_64/macOS `6.12.1`); all 184 tests pass in both environments.
- **Homebrew FFmpeg 9.1 on macOS**: Encoding 16 kHz mono WAV to AAC at `-b:a 64k` can stall; using `-b:a 32k` or 44.1/48 kHz resolves it cleanly (production muxing uses 48 kHz `-b:a 192k`).
- **Single queue consumer**: Never run the Docker `worker` and native macOS `native-worker` concurrently. Both `scripts/shadow.sh native-worker` and `shadow/jobs.py:worker_slot()` enforce this guard.
- **Qt font alias notice**: `launcher.log` logs a harmless 56 ms font alias lookup for `"Cascadia Mono"` on macOS.
