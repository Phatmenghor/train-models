# Next Agent Handover

> **Correction (2026-12-26):** earlier movie timing figures were measured on wrong ASR timestamps. See [reports/final/TIMING_AND_QUALITY_2026-12-26.md](reports/final/TIMING_AND_QUALITY_2026-12-26.md).

**Updated**: 2026-12-26  
**Workspace**: `/Users/shadow/Freelance/train-models` (branch `main`, macOS ARM64 M1 Pro, 16 GiB RAM)  
**Isolated Preview Environment**: `COMPOSE_PROJECT_NAME=shadow-ai-studio-macos-preview`, `SHADOW_DATA_DIR=./data/macos-preview` (`shadow-ai-studio_db` untouched).

## Verified Current State
- **Regression Tests**: **205/205** passing natively on macOS (`73.80 s`) and **205/205** passing offline in ARM64 Docker (`100.39 s`, `--network none`).
- **Real Movies (`Spring in a Small Town`, 1948, Public Domain)**:
  - `30s` (`2da41026259a`, `movie_khmer (2).mp4`): **0 warnings / 0 problems** (clean).
  - `2m` (`1b0936623968`, `movie_khmer (2).mp4`): **0 delayed, 0 early, 0 overruns**, 1 accelerated.
  - `5m` (`9c4634ab28cf`, `movie_khmer (5).mp4`): **0 delayed, 0 early, 0 overruns**, 7 accelerated, 0 script/hallucination leaks.
  - `15m` (`eb083cd4c802`, `movie_khmer (7).mp4`): **2 delayed (`#24` +0.287s, `#170` +0.466s), 0 early, 2 overruns (`#23`, `#169`), 0 translation flags, 0 script/hallucination leaks, 25 accelerated, 0 problems** (down from 63 delayed / 5 early / 40 overruns / 48 accelerated). Unmuted full-duration playback verified (`5/5` tracks).
- **Dashboard Readiness**: `75%` strict overall (`24/32` required completed, `0` pending, `0` failed, `4` blocked, `4` requires review). Separated **Movie Processing: 4/4 completed** vs **Movie Quality: 3 requires review** + 7 independent readiness dimensions.
- **Native Apple Silicon 15m Parity**: `263.60 s` wall (`RTF 0.293`, `1,906.0 MiB` peak RSS) — **3.12× faster** than Docker ARM64 CPU (`822.32 s`).
- **Datasets**: `ntrex128-zh-km/v1` (1,996 test, CC-BY-SA-4.0), `smoke-zh-km/v1` (65/12/10, CC-BY-4.0), and `alt-zh-km/v1` (18,093 train / 1,000 val / 1,000 test, CC-BY-4.0).

## Genuine Remaining External Blockers
1. **Native Khmer Human Listening Approval**: `human_review.json` remains honestly `pending` until a native Khmer speaker reviews the dubbed movies.
2. **Commercial Training Corpus Rights & Speaker Consent**: `alt-zh-km/v1` is CC-BY-4.0 news (not movie dialogue); `OpenSLR 42` is CC-BY-SA-4.0 (ShareAlike); commercial movie-dialogue zh→km corpus and consented Khmer voice recordings are required before commercial training.
3. **Private Windows Migration Archive**: `~/Shadow-Migration-20261226/` is not present on this Mac. When provided, verify `SHA256SUMS` and restore with `scripts/restore_windows.py` into the untouched `shadow-ai-studio_db` volume.
4. **Full-Scale Training**: Requires explicit user authorization and licensed data.
