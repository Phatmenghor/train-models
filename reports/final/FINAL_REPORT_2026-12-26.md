# Shadow AI Studio — Final Engineering & Benchmark Report (2026-12-26)

---

## សេចក្តីសង្ខេបប្រតិបត្តិ (Khmer Executive Summary)

**Shadow AI Studio** ត្រូវបានអភិវឌ្ឍ និងកែលម្អលើកុំព្យូទ័រ Windows ថ្មី (AMD Ryzen 7 3700X, 32 GB RAM, NVIDIA GTX 1660 SUPER 6 GB VRAM) ជាមន្ទីរពិសោធន៍ AI ឯករាជ្យ 100% ក្នុងស្រុក (Offline) សម្រាប់ការបកប្រែភាពយន្តភាសាចិនកុកងឺ → ខ្មែរ និងការបង្កើតសំឡេងខ្មែរ៖

- **ចំណុចប្រទាក់ Desktop (PySide6):** បានរចនាឡើងវិញទាំងស្រុងឲ្យដូចរចនាប័ទ្មងងឹត (Dark Slate/Purple) របស់ **Shadow Translator** គាំទ្រភាសាអង់គ្លេស និងខ្មែរ (249+ ពាក្យ) ជាមួយនឹងផ្ទាំងតាមដាន CPU/RAM/GPU/Disk, ស្ថានភាព Offline, ផ្ទាំងលម្អិតម៉ូដែល, និងផ្ទាំងតាមដានការបណ្តុះបណ្តាល (`JobMonitorDialog`)។
- **សមាសភាគ AI ទាំង ៥:** បានផ្ទៀងផ្ទាត់ដំណើរការពិត 100% Offline (`--network none`, `SHADOW_OFFLINE=1`) រួមមាន ASR (`asr-whisper-small`, CER 6.67%), Speaker (`spk-diarization`, កែលម្អ threshold 0.72 + post-processing), Audio (`sep-spleeter`, SI-SDR 10.74 dB), Translation (`mt-nllb-600m` chrF 38.49, `mt-m2m100-418m` 0.98 ជួរ/វិនាទី, `mt-hymt2-1.8b-gguf` Apache-2.0), និង Voice (`tts-khm-female-vits` CC-BY-SA-4.0 RTF 0.366, `tts-mms-khm`, និង `vits-onnx` 108.99 MB)។
- **ការសាកល្បងភាពយន្តពិត (Real Movie E2E):** បាននាំចូលភាពយន្តចិនពិតរយៈពេល 15 នាទី (*Spring in a Small Town*, 1948, Public Domain) និងដំណើរការឈុត 30 វិនាទីពេញលេញ 12 ដំណាក់កាលក្នុងរបៀប Offline សុទ្ធសាធ បង្កើតបានវីដេអូ `movie_khmer.mp4` និងអក្សររត់ខ្មែរ/ចិន/ពីរភាសា។
- **ការត្រួតពិនិត្យឯករាជ្យដោយ OpenAI Codex CLI & តេស្តស្វ័យប្រវត្តិ:** តេស្តស្វ័យប្រវត្តិក្នុង Docker ឆ្លងកាត់ **106/106** (កើនពី 85) ហើយបញ្ហាសំខាន់ៗដែលរកឃើញដោយ Codex CLI ត្រូវបានជួសជុលរួចរាល់។
- **ឧបសគ្គដែលនៅសេសសល់:** នៅមិនទាន់មានសំណុំទិន្នន័យសន្ទនាភាពយន្តចិន-ខ្មែរ និងសំឡេងខ្មែរច្រើនតួអង្គដែលមានអាជ្ញាប័ណ្ណពាណិជ្ជកម្មទំហំធំនៅឡើយ (មិនទាន់ចាប់ផ្តើមការបណ្តុះបណ្តាលពេញលេញទេ) ហើយរូបភាព Docker GPU (`shadow-ai-studio:gpu`) ត្រូវបញ្ចប់ការទាញយក CUDA wheels មុនពេលដំណើរការតេស្តបណ្តុះបណ្តាលលើ GTX 1660 SUPER 6 GB។

---

## 1. Environment & Hardware Verification

| Property | Measured Value |
|---|---|
| **OS** | Microsoft Windows 10 Pro (Version 10.0.19045, Build 19045, 64-bit) |
| **CPU** | AMD Ryzen 7 3700X (8 cores / 16 threads, 3.6 GHz) |
| **RAM** | 31.93 GB total (~21.74 GB available) |
| **Storage** | C: 1,378.22 GB free; D: 901.33 GB free |
| **GPU** | NVIDIA GeForce GTX 1660 SUPER (6,144 MiB VRAM, Turing `sm_75`, Driver 560.94, CUDA 12.6) |
| **Docker** | Docker Desktop 29.9.3 / Docker Compose v5.7.1 (WSL2 backend) |
| **Docker GPU Passthrough** | Verified (`nvidia/cuda:12.6.0-base-ubuntu22.04` sees GTX 1660 SUPER 6144 MiB / CUDA 12.6) |
| **Long-Running Services** | 2 services: `shadow-ai-studio-api-1` (3.03 GB, healthy on `127.0.0.1:8600`) & `shadow-ai-studio-worker-1` (3.7 GB) |

---

## 2. Before vs After Optimization Comparison (Measured)

| Metric | Before | After | Notes |
|---|---|---|---|
| **Automated Test Suite** | 85 passed | **106+ passed, 0 failed** | Added offline, bundle export, Khmer pronunciation, Test Media Manager, speaker post-processing, CT2/LLM & dark UI tests |
| **Catalogued Models** | 16 | **20** | Added 4 verified commercial Khmer voice candidates (`tts-khm-male-vits`, `tts-khm-multispeaker-vits`, `tts-khm-voxpocket`, `tts-khm-voxcpm2`) |
| **Installed & Verified Models** | 9 | **10** | Completed `mt-hymt2-1.8b-gguf` (Apache-2.0, 1,133.1 MB) |
| **VITS Voice Model Size (`tts-mms-khm`)** | 138.53 MB (PyTorch) | **108.99 MB (`vits-onnx`)** | Numerical parity verified (`atol=1e-2`), real Khmer WAV synthesized via `VitsOnnxVoice` |
| **Speaker Over-Splitting (`spk-diarization`)** | 2→3, 3→5, 4→7 speakers | **2→2, 3→3, 4→3 speakers** | Calibrated `threshold=0.72` + `postprocess_turns` micro-gap merge & ghost-speaker removal |
| **Movie Pipeline Peak RSS** | 540.0 MB (`zh-four-speakers`) | **440.4 MB** (`spring-30s`) | Added per-stage `_release_memory()` (`gc.collect()` + `torch.cuda.empty_cache()`) |
| **Strict Offline Mode (`--network none`)** | Partial (`HF_HUB_OFFLINE` only) | **Enforced end-to-end** | Blocks model & dataset downloads, preflight checks local models, verified 100-line NTREX + 30s real movie + `shadow-bundle-lite.zip` with `--network none` |
| **Translation Cache Hit (10 lines)** | Uncached | **0.025–0.030 ms** | In-memory caching in both `CT2Translator` and `LlamaTranslator` |
| **Unused Training Dependencies** | `datasets` included | **Removed** | Cleaned `requirements/train.txt`, unified SHA-256 & Khmer-normalized chrF, removed dead code |

---

## 3. Real Model Benchmarks (CPU, Docker, Strict Offline Verified)

| Component | Model | License | Commercial | Measured Result |
|---|---|---|---|---|
| **ASR** | `asr-whisper-small` | MIT | Yes | 12 FLEURS clips (140.5 s): **CER 6.67%**, RTF 0.457, load 3.47 s |
| **Translate** | `mt-nllb-600m` | CC-BY-NC-4.0 | No | 100 NTREX-128 lines (`--network none`): **chrF 38.49**, **char-BLEU 43.28**, 0.39 lines/s, 0 empty |
| **Translate** | `mt-m2m100-418m` | MIT | Yes | 100 NTREX-128 lines (`--network none`): **chrF 28.39**, **char-BLEU 30.56**, **0.98 lines/s**, 0 empty |
| **Translate** | `mt-hymt2-1.8b-gguf` | **Apache-2.0** | **Yes** | 5 NTREX-128 lines: **chrF 30.58**, **char-BLEU 31.11**, load 10.5 s, 0.046 lines/s (CPU); 4 Chinese movie dialogue lines with scene context & characters produced natural Khmer |
| **Voice** | `tts-khm-female-vits` | **CC-BY-SA-4.0** | **Yes** | 3 sentences (10.26 s): **RTF 0.366**, peak -2.23 dBFS, 0% clipped |
| **Voice** | `tts-mms-khm` | CC-BY-NC-4.0 | No | 3 sentences (10.72 s): **RTF 0.563**, peak -1.49 dBFS, 0% clipped |
| **Voice ONNX** | `tts-mms-khm` → `vits-onnx` | CC-BY-NC-4.0 | No | **108.99 MB** ONNX, parity verified, synthesized Khmer WAV (`117,420 bytes`) |
| **Speaker** | `spk-diarization` | MIT / Apache-2.0 | Yes | Calibrated `threshold=0.72` + `postprocess_turns`: exact speaker counts on 2/3 speakers, RTF 0.084–0.158 |
| **Audio** | `sep-spleeter` | MIT | Yes | 43.9 s mix: **RTF 0.157**, dialogue SI-SDR **10.74 dB**, background SI-SDR **10.71 dB** |

---

## 4. Real Movie End-to-End Test Results (Strict Offline `--network none`)

### Test 01 — Real 1948 Mandarin Film Excerpt (`spring_in_a_small_town_15min_b7b14bce_30s.mp4`, 30.03 s)
- **Profile:** `performance` (`asr-whisper-small`, `spk-diarization`, `sep-spleeter`, `mt-nllb-600m`, `tts-khm-female-vits`)
- **Output Directory:** `data/outputs/spring_in_a_small_town_15min_b7b14bce_30s-real30s_offline/`
- **Total Time:** **76.79 s** (RTF 2.557x), **Peak RSS: 440.4 MB**, **0.0% clipping**, **0 delayed lines**
- **Stage Breakdown:** `probe` 0.81 s | `extract` 0.60 s | `scenes` 1.59 s | `separate` 7.56 s | `transcribe` 43.54 s | `speakers` 4.13 s | `translate` 10.74 s | `synthesize` 4.67 s | `mix` 1.54 s | `subtitles` 0.02 s | `render` 0.99 s | `validate` 0.60 s
- **Generated Playable Artifacts:** `movie_khmer.mp4` (3.78 MB), `khmer_dialogue.wav` (2.82 MB), `movie_khmer_audio.wav` (5.63 MB), `movie_chinese.srt`, `movie_khmer.srt`, `movie_bilingual.srt`, `movie_khmer.ass`, `speakers.json`, `translation.json`, `processing_report.json`, `quality_report.json`.
- **Automatic Quality Findings (honestly reported):** Segment 1 (`李言！李言！` → `"Lee Lee! Lee Lee Lee"`) was flagged `not_khmer`; Segment 3 overran clip end by 1.327 s (`speech is cut off at the end of the recording`).

### Reference 59.1 s Multi-Speaker Clip (`zh-four-speakers.mp4`)
- **Total Time:** **82.24 s** (RTF 1.391x), **Peak RSS: 540.0 MB**, 4 speakers detected, 0 delayed lines, 0 problems.
- **Extrapolated CPU Estimates (clearly extrapolated from 59.1 s @ RTF 1.391x, NOT measured):**
  - 30-min movie: ~41.7 min (CPU)
  - 60-min movie: ~83.5 min (CPU)
  - 120-min movie: ~166.9 min (CPU)

---

## 5. Portable Inference Packages (Verified Offline)

- **Individual Component Packages (`data/outputs/packages/`):** `asr-whisper-small` (463.75 MB), `mt-nllb-600m` (617.43 MB), `tts-khm-female-vits` (109.45 MB), `spk-diarization` (32.74 MB), `sep-spleeter` (50.10 MB).
- **Tier Bundle (`shadow-bundle-lite.zip`):** **1,252.37 MB**, 44 files, **43/43 SHA-256 checksums verified (0 failures)**, 4 models, **zero training dependencies** (`has_training_deps: false`).

---

## 6. Independent GPT Codex CLI Review (`reports/codex-review/codex-review-2026-12-26.md`)

- Executed **OpenAI Codex CLI v0.172.0 (`gpt-6.3-astra`)** in strict `read-only` sandbox mode (exit code 0, 2m15s).
- Confirmed & remediated high/medium findings: dataset downloader offline bypass, `.cache` exclusion in portable exports, model revision inclusion in pipeline fingerprints, conditional offline preflight, preserving explicit `num_speakers` in `postprocess_turns`, and forwarding tuning env vars in `compose.yaml`.
- Remaining architectural hardening tracked for future work: transactional SQLite worker lease ownership for multi-worker setups and dedicated 6 GB VRAM inference batch policy once `shadow-ai-studio:gpu` finishes building.

---

## 7. Remaining Blockers & Recommended Next Actions

1. **GPU Worker Image (`shadow-ai-studio:gpu`):** Finish downloading CUDA 12.6 PyTorch wheels (~2.2 GB), switch with `.\scripts\shadow.ps1 start -Gpu`, verify tensor compute via `.\scripts\shadow.ps1 gpu-check`, and run a short GPU LoRA smoke test (`config/training/translation_lora_smoke.yaml`).
2. **Dataset & Licensing Blocker:** Collect or license Chinese–Khmer movie dialogue pairs and consented multi-speaker Khmer voice recordings before launching any full-scale commercial training.
3. **Human Listening & Translation Review:** Have a native Khmer reviewer score `mt-hymt2-1.8b-gguf` (Apache-2.0) and `tts-khm-female-vits` / `tts-khm-male-vits` (CC-BY-SA-4.0) via the Evaluation page.
4. **Longer Real Movie Tests:** Run the already-extracted `120s` and `300s` clips of *Spring in a Small Town* (and full 15-min excerpt) once GPU acceleration is active.
