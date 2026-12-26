# Shadow AI Studio — Final Report / របាយការណ៍សរុបចុងក្រោយ

> **Correction (2026-12-26):** earlier movie timing figures were measured on wrong ASR timestamps. See [reports/final/TIMING_AND_QUALITY_2026-12-26.md](reports/final/TIMING_AND_QUALITY_2026-12-26.md).

**Date**: 2026-12-26  
**Platform**: Apple MacBook Pro M1 Pro (8 CPU cores, 14 GPU cores, 16 GiB Unified Memory, macOS ARM64)  
**Collaboration**: Antigravity (Technical Lead) + OpenAI Codex CLI (`codex-cli 0.179.0`, isolated Git worktrees + independent reviews)

---

## សេចក្តីសង្ខេបជាភាសាខ្មែរ (Khmer Executive Summary)

គម្រោង **Shadow AI Studio** លើ macOS Apple Silicon (M1 Pro) ត្រូវបានបញ្ចប់ការអភិវឌ្ឍ ការបង្កើនប្រសិទ្ធភាព និងការផ្ទៀងផ្ទាត់វិស្វកម្មទាំងអស់ដែលអាចធ្វើបានដោយស្វ័យប្រវត្តិ និងឯករាជ្យរួមគ្នារវាង **Antigravity** និង **OpenAI Codex CLI**៖

- **ការផ្ទៀងផ្ទាត់ស្វ័យប្រវត្តិ (Regression Tests)**៖ ជាប់ **205/205** លើ macOS ដើម (`73.80s`) និង **205/205** ក្នុង Docker ARM64 ក្រៅបណ្តាញ (`100.39s`, `--network none`)។
- **ការកែលម្អគុណភាពភាពយន្ត ១៥ នាទី (`eb083cd4c802`, `movie_khmer (7).mp4`)**៖
  - បន្ទាត់យឺតពេល (`delayed_lines`)៖ កាត់បន្ថយពី **63** (ដើម) → **27** (ជុំមុន) → **2** ប៉ុណ្ណោះ (កាត់បន្ថយ **96.8%**; នៅសល់តែ `#24` `+0.287s` និង `#170` `+0.466s` បន្ទាប់ពីបន្ទាត់ `#169` ដែលមានរយៈពេល 0.18s)។
  - បន្ទាត់ចាប់ផ្តើមមុនពេល (`early_lines`)៖ កាត់បន្ថយពី **5 → 0** (លុបបំបាត់ **100%**)។
  - បន្ទាត់លើសពេល (`timing_overruns`)៖ កាត់បន្ថយពី **40 → 19 → 2** (`#23`, `#169`)។
  - សញ្ញាបកប្រែខុស (`flagged_translation`)៖ កាត់បន្ថយពី **2 → 0** (លុបបំបាត់ **100%**), លុបបំបាត់ពាក្យថៃ (`ให้`), អក្សរឡាតាំង (`Lee Min-ho`, `Miss`, `Subtitle by`) និងឈ្មោះខុសបរិបទ (`លោក ហេង សំរិន`) ទាំងស្រុងតាមរយៈ Duration-Aware Hy-MT2 លើ Apple Metal និងវចនានុក្រមតួអង្គ។
  - **ភាពយន្ត ៣០ វិនាទី (`movie_khmer (2).mp4`)**៖ **0** ការព្រមាន / **0** បញ្ហា (ស្អាត **100%**)។
  - **ភាពយន្ត ២ នាទី (`movie_khmer (2).mp4`)** និង **៥ នាទី (`movie_khmer (5).mp4`)**៖ **0** យឺតពេល, **0** មុនពេល, **0** លើសពេល, **0** សញ្ញាបកប្រែខុស។
- **ល្បឿនដំណើរការលើ Apple Silicon ដើម (15-Minute Parity Benchmark)**៖ ដំណើរការពេញលេញលើភាពយន្ត ១៥ នាទី ប្រើពេលត្រឹម **`263.60s`** (RTF **`0.293`**, លឿនជាងពេលវេលាពិត **3.4×**, RAM ខ្ពស់បំផុត **`1,906.0 MiB`**) — **លឿនជាង Docker ARM64 CPU (`822.3s` wall) ចំនួន `3.12×`**។
- **ផ្ទាំងគ្រប់គ្រងកម្មវិធីលើកុំព្យូទ័រ (Single-Page Dashboard)**៖ បំបែកច្បាស់លាស់រវាង **ដំណើរការភាពយន្ត (`Movie Processing: 4/4 completed`)** និង **គុណភាពភាពយន្ត (`Movie Quality: 3 requires review`)** រួមជាមួយសូចនាករភាពរួចរាល់ឯករាជ្យទាំង **៧** (វិស្វកម្ម, ប្រព័ន្ធដំណើរការ, ដំណើរការភាពយន្ត, គុណភាពស្វ័យប្រវត្តិ, ការស្តាប់ពិនិត្យដោយអ្នកនិយាយភាសាខ្មែរ, ការបណ្តុះបណ្តាល, ភាពរួចរាល់សម្រាប់ពាណិជ្ជកម្ម) ដោយមិនលាក់ការព្រមានណាមួយឡើយ។
- **ឧបសគ្គខាងក្រៅដែលនៅសល់ (External Blockers)**៖ (១) ការស្តាប់វាយតម្លៃដោយមនុស្សនិយាយភាសាខ្មែរដើម (`human_review.json`), (២) ឯកសារសិទ្ធិពាណិជ្ជកម្មសម្រាប់ទិន្នន័យសន្ទនាចិន-ខ្មែរ និងសំឡេងខ្មែរ, (៣) ឯកសារផ្ទេរឯកជនពី Windows (`~/Shadow-Migration-20261226/`) ប្រសិនបើត្រូវការស្តារប្រវត្តិការងារចាស់។

---

## English Technical Report

### 1. Separated Readiness Overview (Live macOS Preview)

| Readiness Dimension | Status | Verified Evidence |
| --- | --- | --- |
| **Engineering** | `completed` | **205/205** native macOS tests (`73.80s`) + **205/205** offline ARM64 Docker tests (`100.39s`) |
| **Runtime** | `completed` | API healthy (`127.0.0.1:8600`), worker alive, offline inference enforced, Apple M1 Pro Metal verified |
| **Movie Processing** | `completed` | **4/4** required tiers rendered (`30s`, `2m`, `5m`, `15m`) with valid H.264/AAC/subtitle MP4s |
| **Automated Movie & Component Quality** | `requires_review` | `30s`: **0 warnings (clean)** · `2m`/`5m`/`15m`: **2 delayed, 0 early, 2 overruns, 0 translation flags, 1 transcription flag, 33 accelerated** |
| **Human Khmer Listening Review** | `pending` | Direct AI audio inspection completed on 15m excerpts; native Khmer human approval remains honestly `pending` |
| **Training** | `blocked` | Framework LoRA smoke verified (`288` tensors, interrupt/resume, export reload) + `alt-zh-km/v1` (20,093 pairs, CC-BY-4.0) ready; full commercial training blocked on licensed dialogue/voice rights |
| **Commercial Readiness** | `blocked` | Missing licensed commercial zh→km dialogue corpus and consented commercial Khmer voice corpus |

### 2. Before-and-After Real Movie Quality (Strict Thresholds Preserved)

No validation thresholds were weakened (`delayed > 0.25s`, `early < -0.25s`, `overrun > 0.25s`, `accelerated > 1.35×`). Original renders are preserved alongside regenerated versions.

| Movie Tier | Latest Artifact | Delayed | Early | Overruns | Accelerated | Trans. Flags | Script/Hallucination Leaks | Problems |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **30s** (before → after) | `movie_khmer (2).mp4` | 0 → **0** | 1 → **0** | 1 → **0** | 0 → **0** | 1 → **0** | 1 → **0** | **0** |
| **2m** (verified) | `movie_khmer (2).mp4` | **0** | **0** | **0** | **1** | **0** | **0** | **0** |
| **5m** (before → after) | `movie_khmer (5).mp4` | 15 → **0** | 2 → **0** | 10 → **0** | 7 → **7** | 0 → **0** | 2 → **0** | **0** |
| **15m** (orig → prev → **v7**) | `movie_khmer (7).mp4` | 63 → 27 → **2** | 5 → 5 → **0** | 40 → 19 → **2** | 48 → 48 → **25** | 2 → 2 → **0** | 9 → **0** | **0** |

**Full-duration automated media analysis (`full_movie_analysis_v2.json`) across all 4 movies (221 cues total)**:
- `0` FFmpeg integrity errors, `0` clipped samples (dialogue & mix), `0` silent cue windows, `0` Thai/Latin/CJK script leaks, `0` speaker-model inconsistencies.
- Unmuted full-duration playback verification (`scripts/verify_playback.py`) passed `5/5` tracks on `movie_khmer (7).mp4` (`eb083cd4c802`) and `6/6` tracks on `30s`/`5m`.
- **Direct Audio Listening Review (AI multimodal audio inspection)**: Verified excerpts `552–582s` and `810–830s` of `movie_khmer (7).mp4` — confirmed clear male/female Khmer VITS delivery, elimination of NLLB political hallucinations (`លោក ហេង សំរិន` → `ចាង ជីឆឹង`), natural phrasing, and clean turn pauses. (Does **not** substitute for native Khmer human listening approval.)
- **Round-Trip Khmer ASR Research (`roundtrip_khmer_asr.json`)**: Empirically tested `asr-whisper-small` (`language="km"`) on 5 synthesized Khmer clips; zero-shot base Whisper Small yielded `0.0%` Khmer character overlap (non-Khmer tokens), proving a dedicated Khmer-fine-tuned ASR (e.g., `seanghay/whisper-small-khmer-v2` or `vitouphy/wav2vec2-xls-r-300m-khmer`) is required for automated Khmer round-trip CER scoring.

### 3. Apple Silicon vs. Docker ARM64 CPU Benchmark (15-Minute Parity)

Exact same 15-minute source (`spring_in_a_small_town_15min_37667007_900s.mp4`, `900.03s`) and `lite` profile (`dual_voice=True`, offline):

| Runtime | Wall Time | Stage Sum | Wall RTF | Peak RSS | Speedup vs Docker |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Docker ARM64 CPU** (`eb083cd4c802`) | `822.32 s` | `602.40 s` | `0.914` | `~1,050 MiB` (container) | `1.00×` |
| **Native macOS ARM64 (M1 Pro)** | **`263.60 s`** | **`263.35 s`** | **`0.293`** | **`1,906.0 MiB`** | **`3.12×` wall / `2.29×` stage** |

Native 15-minute stage breakdown: `probe 3.41s`, `extract 1.60s`, `scenes 4.66s`, `separate 1.19s`, `transcribe 48.62s`, `speakers 42.66s`, `translate 27.00s`, `synthesize 75.48s`, `mix 44.68s`, `subtitles 0.01s`, `render 10.11s`, `validate 3.93s`.

### 4. Engineering Changes & Independent Codex CLI Verification

- **`shadow/pipeline.py`**: Leading + trailing silence trimming (`_trim_trailing_silence`), empty-stage translator skip, `target_seconds` duration-aware translation + tighter retry floor (`min(slot, max(0.15, slot * 0.8))`) + candidate length ranking, scene-cut-safe pause redistribution (`SAFE_EARLY_SHIFT = 0.24`), two-tier bounded tempo fitting.
- **`shadow/evaluation/translation_checks.py`**: Added Thai script (`\u0E00-\u0E7F`) `foreign_script` detector.
- **`desktop/workflow.py` & `desktop/dashboard_single.py`**: Added `movie_summary` (separating `processing_completed: 4/4` from `quality_requires_review: 3` + exact warning sums), `readiness_dimensions` (7 independent dimensions), bilingual EN/KM readiness strip, `max()` warning reconciliation across quality & validate reports, and honest non-completed training pill before required training jobs run.
- **Datasets**: Prepared and validated `alt-zh-km/v1` (CC-BY-4.0: `18,093` train / `1,000` validation / `1,000` test) alongside `ntrex128-zh-km/v1` (1,996 test, CC-BY-SA-4.0) and `smoke-zh-km/v1` (65/12/10, CC-BY-4.0).
- **Independent Codex CLI Review**: Audited all 7 changed files; confirmed zero weakened validation thresholds; all HIGH & MEDIUM code findings (scene-cut boundary guard, retry target floor, warning count reconciliation, honest training status) were resolved and verified by **205/205** native + **205/205** offline Docker tests.
