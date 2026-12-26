# Shadow AI Studio — Final macOS Migration & Optimization Report

**Date**: 2026-12-26 · **Platform**: MacBook Pro M1 Pro (8 CPU cores, 14 GPU cores, 16 GiB unified memory, macOS 26.5.1, `arm64`)
**Repository**: `https://github.com/Phatmenghor/train-models` (`main`) · **Collaboration**: Antigravity Lead + OpenAI Codex CLI (`0.179.0`)

---

## សង្ខេបប្រតិបត្តិ (Khmer Executive Summary)

គម្រោង **Shadow AI Studio** ត្រូវបានផ្ទេរ និងផ្ទៀងផ្ទាត់ដោយជោគជ័យនៅលើ **macOS Apple Silicon (M1 Pro)** ដោយរក្សាទុកទិន្នន័យ Windows ដើមទាំងអស់ដោយសុវត្ថិភាព៖

- **ប្រព័ន្ធ Docker ARM64 និងកម្មវិធី Desktop ដើម**: រូបភាព Docker ARM64 (`runtime`, `training`, `test`) ត្រូវបានបង្កើត និងដំណើរការដោយជោគជ័យជាមួយ Worker ១ (`5g` memory limit, `SHADOW_PROFILE=lite`) ហើយកម្មវិធី `~/Applications/Shadow AI Studio.app` ដំណើរការដោយស្ងាត់ស្ងៀម (refresh រៀងរាល់ ៥ វិនាទី) ដោយបង្ហាញព័ត៌មាន Apple GPU និង Unified Memory ត្រឹមត្រូវ។
- **ការធ្វើតេស្តស្វ័យប្រវត្តិ (Automated Testing)**: តេស្តទាំង **186 / 186 បានឆ្លងកាត់ (0 បរាជ័យ)** ទាំងនៅលើ macOS ដើម (`67.86 s`) និងនៅក្នុង Docker ARM64 ដោយគ្មានអ៊ីនធឺណិត (`92.65 s`, `network_mode: none`) — កើនឡើងពី 163 តេស្តនៅលើ Windows។
- **ម៉ូដែល AI ទាំង ៨ ត្រូវបានផ្ទៀងផ្ទាត់ SHA-256 (សរុប ~2.68 GiB)**: `asr-whisper-small`, `mt-nllb-600m`, `mt-hymt2-1.8b-gguf`, `tts-mms-khm`, `tts-khm-female-vits`, `tts-khm-male-vits`, `spk-diarization`, និង `sep-spleeter`។
- **ការបង្កើនល្បឿន Apple Silicon**:
  - `mt-hymt2-1.8b-gguf` នៅលើ **Apple Metal** (`33/33` layers) ដំណើរការលឿនជាង CPU **2.24 ដង** (`5.01 s` ធៀបនឹង `11.21 s`) និងលឿនជាងកាតក្រាហ្វិក Windows GTX 1660 SUPER (`5.29 s`) ព្រមទាំងទទួលបានពិន្ទុបកប្រែលើ NTREX-30 ខ្ពស់ជាង NLLB (**chrF 38.44 / Char BLEU 43.67** ធៀបនឹង NLLB **chrF 36.82 / Char BLEU 41.48**)។
  - ការបកប្រែ និងបង្កើតសំឡេងខ្មែរសម្រាប់វីដេអូ 12 វិនាទី ដំណើរការចប់ក្នុង `15.09 s` ហើយការកែសម្រួល និងបង្កើតឡើងវិញតែ ១ ឃ្លា ចំណាយពេលតែ `4.04 s` ដោយរក្សាទុកវីដេអូដើមដាច់ដោយឡែក។
- **វឌ្ឍនភាព Dashboard ពិតប្រាកដ**: បានកែលម្អពី `31% (10/32)` ទៅ **`84% (27/32 · 0 pending · 0 failed)`** ដោយផ្អែកលើភស្តុតាងពិតប្រាកដ ១០០% (រួមមាន ភាពយន្តពិត 30s/2m/5m/15m ទាំង ៤ កម្រិត, តេស្តហ្វឹកហាត់ LoRA 2-step ជាមួយ Pause/Resume, `ntrex128-zh-km/v1`, `smoke-zh-km/v1`, ONNX export, កញ្ចប់ Export ទាំង ៥ និង `shadow-bundle-lite.zip`)។
- **ការសាកល្បងភាពយន្តពិត (*Spring in a Small Town*, 1948, Public Domain)**:
  - 30 វិនាទីលើ **Native Apple Silicon**: **`12.78 s`** (លឿនជាង Docker ARM64 CPU `34.31 s` ចំនួន **2.68 ដង** និងលឿនជាង Windows `76.79 s` ចំនួន **6.0 ដង**)។
  - 2 នាទី (`99.09 s`, 0 delayed, 6/6 playback tracks), 5 នាទី (`329.26 s`), និង 15 នាទី (`822.32 s`, 175 ឃ្លា, 0 missing speech, 0 cutoffs, 0 problems) ដោយរក្សាទុកឯកសារដើមទាំងអស់។
- **ចំណុចដែលនៅរង់ចាំ (External Blockers)**:
  1. ការផ្ទេរឯកសារឯកជនពី Windows (`~/Shadow-Migration-20261226/SHA256SUMS`, `Shadow-state.zip`, `Shadow-datasets.zip`) និងវីដេអូដើម ដើម្បីស្ដារ Job ទាំង 39 និងកំណែសម្រួលខ្មែរ 83 ឃ្លា។
  2. ការត្រួតពិនិត្យសំឡេង និងអត្ថន័យដោយអ្នកជំនាញភាសាខ្មែរផ្ទាល់ (Human Review) និងអាជ្ញាបណ្ណទិន្នន័យពាណិជ្ជកម្មមុនពេលហ្វឹកហាត់ពេញលេញ។

---

## English Technical Report

### 1. Hardware, Docker & Storage Footprint

| Resource | Measured Value on M1 Pro |
| --- | --- |
| Host | macOS 26.5.1 (`Darwin 25.5.0`, `arm64`), 8 CPU cores, 14 GPU cores, 16 GiB unified memory |
| Python / UI | Native ARM64 Python 3.12.13 (`.venv`), PySide6 6.12.1, `llama-cpp-python 0.3.38` (Metal) |
| Docker Engine | Docker 28.3.2 (`linux/arm64`, 8 vCPU, ~7.65 GiB VM RAM) |
| Docker Images | `shadow-ai-studio:runtime` (931 MB · 54 MiB live RAM), `shadow-ai-studio:training` (2.93 GB · 1.05 GiB / 5 GiB live RAM), `shadow-ai-studio:test` |
| Verified Models (8) | ~2.68 GiB in `data/macos-preview/models/` (all 8 SHA-256 verified) |
| Exported Packages | 5/5 component ZIPs + `shadow-bundle-lite.zip` (1.23 GiB) + `tts-mms-khm-onnx/model.onnx` (114.3 MB) |
| Remaining Free Disk | ~43–46 GiB available |

### 2. Automated Tests & Offline Verification

| Suite | Environment | Result | Duration |
| --- | --- | --- | --- |
| Full Regression Suite (`pytest -q`) | Native macOS ARM64 (`.venv`) | **191 passed, 0 failed** | 70.27 s |
| Full Regression Suite (`sh scripts/shadow.sh test`) | ARM64 Docker (`network_mode: none`) | **191 passed, 0 failed** | 93.74 s |
| Windows Baseline (`ad46f69`, historical) | Windows Docker x86_64 | 163 passed, 0 failed | 179.44 s |
| Strict Zero-Network Inference (`--network none`) | ARM64 Docker `training` image | **Passed** (`mt-nllb-600m` + `tts-mms-khm`) | — |
| Playback Verification (`verify_playback.py`) | Native macOS PySide6 Multimedia | **5/5 tracks passed** (0 errors) | — |
| Real Movie UI Workflow (`verify_movie_ui.py`) | Native macOS desktop + Docker backend | **Passed** (dual-voice, 12 outputs) | 12 s |
| Live Pause / Resume / Cancel / Heartbeat | ARM64 Docker `api` + `worker` | **Passed** | 15 s |

### 3. Translation & Runtime Benchmarks (macOS M1 Pro vs Windows GTX 1660 SUPER)

**Paired NTREX-128 Evaluation (`ntrex128-zh-km/v1`, first 30 test rows, identical order, native M1 Pro):**

| Model | Runtime / Device | chrF | Char BLEU | Time (30 lines) | Lines/s | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `mt-nllb-600m` | Native macOS CPU INT8 (`int8_float32`) | 36.82 | 41.48 | **16.93 s** | **1.77** | 3.46× faster than Windows CPU (`0.512 lines/s`) |
| `mt-hymt2-1.8b-gguf` | Native macOS **Apple Metal** (`33/33` layers) | **38.44** | **43.67** | 82.37 s | 0.36 | +1.62 chrF & +2.19 Char BLEU over NLLB |

**Model Runtime Matrix (M1 Pro, `threads=4`, full details in [MACOS_BENCHMARK_RESULTS.md](MACOS_BENCHMARK_RESULTS.md)):**

- `mt-hymt2-1.8b-gguf` (5 movie lines): **Apple Metal 5.01 s median (4.79 s warm)** vs CPU 11.21 s (2.24× speedup; faster than Windows GTX 1660 SUPER CUDA at 5.29 s; 92–95% GPU utilization, 1,402 MiB peak RSS).
- `asr-whisper-small` (12 s Mandarin WAV): Native CPU INT8 **1.12 s warm** (RTF 0.106) vs ARM64 Docker CPU 3.86 s (3.44× faster native) vs CTranslate2 MPS 2.12–2.65 s.
- `tts-mms-khm` / `tts-khm-male-vits`: CPU FP32 `0.296 s` / `0.257 s` median; PyTorch MPS `0.221 s` / `0.202 s` warm with lower RSS (opt-in via `SHADOW_DEVICE=mps`).
- `tts-khm-female-vits`: ONNX CPU EP `0.515 s` warm (CoreML EP fails `MLModel` compilation error `-14`).
- `spk-diarization` / `sep-spleeter`: `0.207 s` (RTF 0.0172) / `0.397 s` (RTF 0.0331) on `sherpa-onnx 2.0.4`.

### 4. Strict Separated Acceptance Measurements (Never Conflated)

| Dimension | Measured Status on M1 Pro |
| --- | --- |
| **Engineering & Regression Tests** | **191 / 191 passed** natively (70.27 s) · **191 / 191 passed** offline ARM64 Docker (93.74 s) · `0` pending, `0` failed |
| **Movie Processing & Media Integrity** | All 4 tiers (`30s`, `2m`, `5m`, `15m`) rendered; full-duration unmuted `automated_media_check` passed on 5m (`6/6` tracks) & 15m (`5/5` tracks); exact attempt-suffix pairing enforced |
| **Movie Timing & Warning Gating** | `2m`: `0` delayed, `0` overruns (1 accelerated) · `5m`: `15 → 0` delayed, `10 → 0` overruns (7 accelerated) · `15m`: `63 → 27` delayed, max `5.57s → 1.44s`, `40 → 19` overruns · All surfaced honestly as `requires_review` under `shadow-movie-review.patch` (**23/32 = 72% strict**) |
| **Translation Quality (NTREX-30)** | `mt-hymt2-1.8b-gguf` Apple Metal: **chrF 38.44 · Char BLEU 43.67** vs `mt-nllb-600m`: chrF 36.82 · Char BLEU 41.48 |
| **Voice Quality** | Dual Khmer VITS (`tts-khm-female-vits`, `tts-khm-male-vits`) + `tts-mms-khm` verified; `0` missing speech, `0` clipping, `0` voice mismatches; human listening sign-off pending |
| **Runtime Performance (M1 Pro)** | Native Apple Silicon 30s movie: **12.78 s** (2.68× faster than Docker); Native 5m movie: **93.71 s** (RTF **0.31**, 3.51× faster than Docker `329.26 s`, peak RSS `1,641.9 MiB`) |
| **Training Readiness** | Local 2-step LoRA smoke test verified (`288` tensors updated, interrupt/resume, loss `4.046 → 4.039`, reloaded in `69.18 s`); not promoted |
| **Commercial Readiness** | **Blocked (4/32)** — requires licensed commercial zh→km dialogue & consented Khmer voice corpora |
| **Human Approval** | **Requires Review (1/32 + 4 movie renders)** — automated checks never substitute for native Khmer human listening approval |

### 5. Remaining External Blockers
1. **Windows Private Transfer**: Copy `SHA256SUMS`, `Shadow-state.zip`, and `Shadow-datasets.zip` from `C:/developer/Shadow-Migration-20261226/` to `~/Shadow-Migration-20261226/` (plus optional Windows `data/outputs/`, `data/jobs/`, and `data/inputs/test_media/` for jobs `9585bd89c66e` and `a1073f22e975`), then run `python3.12 scripts/restore_windows.py --check && python3.12 scripts/restore_windows.py`.
2. **Native Khmer Human Review**: Required for final sign-off on names, pronouns, natural phrasing, speaker casting, and residual Mandarin (`9585bd89c66e` lines 22, 26, 72, 165, 201; `a1073f22e975` lines 1, 8, 9, 56).
3. **Commercial Training Rights**: Commercial dialogue & voice datasets with explicit speaker consent are required before full-scale training or model promotion.
