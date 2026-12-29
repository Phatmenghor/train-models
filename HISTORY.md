# History (append-only; newest last)

Not needed to resume. Read only to find out why something was done. Details are in `git log`.

## 2026-12-26
- Fixed Whisper timestamp errors that played dubbed speech up to 73 s early; earlier movie figures were wrong.

## 2026-12-27
- Better recognition and translation defaults, pitch-based casting, To Do tab, per-line job logs.
- Disk cleanup approved and done (about 117 GB freed).
- UI tested by real clicks; five UI bugs fixed (`7547c1c`, `e165d9a`).
- `asr-whisper-base` downloaded; the failed `ultralite` job then completed.
- ALT zh-km (news, CC BY 4.0) imported and validated as `alt-zh-km-news`, 18,093 rows, 1,326 `number_lost`
  flags. No rights record: the gate needs film dialogue and person-reviewed records. Its own split is all
  train, so train from `alt-zh-km/v1`.
- Translation training test `0a3870e9c155` (`alt-news-smoke`, 30 LoRA steps, CPU): chrF 11.19 to 11.68 on
  20 samples. A full epoch is estimated at 13 h.
- OpenSLR 42 (CC BY-SA 4.0) downloaded and imported as `openslr42-km-male`: 2,906 recordings, 16 speakers,
  3.97 h. Zip sha256 `c0ec9c04...2591`. Voice training needs CUDA.
- Film rows: AI shortening through the app's edit API, labelled "AI-edited".

- 2026-12-27 14:06: resumed. Fixed helper-script detection (status.py showed "none" and keep_shortening could miss a running copy started by full path). Host tests: 233 passed.
- 2026-12-27: Codex proofread the Khmer report (wording fixed, overstated claims softened). Antigravity heard the warning-free 30 s dub and still found wrong words, dropped text, Mandarin bleed and one wrong-gender line (AI opinion only).
- 2026-12-27: Codex fixed 10 desktop UI defects (hidden-line editing, speaker-only save, null translation, voice list, export overwrite, stale lists, training task, glossary on language switch, Review button); host tests 247 passed.
- 2026-12-27: Docker test had hung on a new UI test (image has no QtMultimedia); those tests now skip there. Fixed Codex review findings (isolated renderer guard, partial separator install, stale report re-render, API token, stale dataset search, paths with spaces). Host 247 passed; Docker 240 passed, 7 skipped.
- 2026-12-27: Antigravity on the 15 min film: husband in a female voice (speaker clusters merged people) and undubbed Mandarin (lines stretched over 15 s of silence). Split at 3 s silences (test added), added AI casting to ai_review_job.py. 248 tests passed.
- 2026-12-27: Khmer subtitles burned into the picture by default (shadow/captions.py; Mac ffmpeg has no libass), with a UI choice; button "&" labels fixed; per-character casting in ai_review_job.py. Host 250 passed; Docker 240 passed, 7 skipped. 15 min job 4dcfa52a2936 re-rendered with 5 characters, no automated warnings (not yet re-listened). Codex's VAD-free recovery pass not merged: over 40 min on the 15 min audio without finishing.
- 2026-12-27: Added the optional local VoxPocket voice via an isolated VoxCPM worker, with persistent
  character references, per-line emotion, and existing tempo fit. Fake-child and related host tests passed
  (105). Real model inference was outside this task.
- 2026-12-27: Tested the real desktop app on the 30 s clip (start, pause, resume, review playback). Fixed a missing Pillow in the Docker API that broke all movie jobs; kept original audio away from speech; VoxPocket benchmarked and used on a 30 s re-render (AI ratings only). Host 264 passed; Docker tests not rerun.
- 2026-12-27: Opened all 13 Tools pages in the desktop app, ran a translation and a voice test there, checked Khmer mode. Fixed the dialog auto-refresh and one untranslated string (host 268 passed).
- 2026-12-27: Female characters now get the female voice; distinct pitches per character; UVR KARA 2 separation replaces Spleeter when installed (blind AI listening 7/10 vs 3/10). Docker rebuilt; host 271 passed.
- 2026-12-27: VoxCPM2 did not fit 16 GB; separation uses all cores; disk check at job start; worker-kill recovery and bad-input tests passed; 5 min film started from the app.
- 2026-12-27: Gemini made the default translator with pause on failure; native Apple Silicon worker; steady background level; VoxCPM2 removed.

## 2026-12-29: all-in-one app and Router Connect Hub
- Removed the need for the API server, port 8600, worker daemon and Docker in the default mode.
- New hub page (glass theme, neon pipes, inspector, terminal bar), per-job processes, batch folder, VoxCPM2 4-bit MLX adapter. Host tests 290 passed.
- Hub polish (SVG icons, hover previews, live load). VoxCPM2 4-bit installed; 30 s film end to end in the app: 164 s, 4 lines overran. Tests 293 passed.
- Removed VITS/MMS/VoxPocket, voice training and the local film translator; VoxCPM2 and Gemini only; per-film reuse of separation and transcript. Real 30 s renders 101 s then 31 s. Tests 278 passed.
- 2026-12-29: Real 20 min episode dubbed (515+ lines, job 322dd8160072). Compact Gemini translation (517/517 in one request, 71 s vs 198 s), Gemini Web bridge, MLX Whisper, character voice cast, smoother mix, hub watch mode. 21 GB of old runs deleted at the user's request. Tests 293 passed.
- 2026-12-29: Fixed spoken speaker codes, added line time limits (overruns 184 -> 22), speaker merging, Khmer interface; QA of job ddd4b014ff96. Tests 296 passed.
- 2026-12-29: One-request translation, model discovery big to small, quota estimate on the Gemini card, hub polish; 3 min clip automatic on a free key (job f64dc88b79f4). Tests 316 passed.
- 2026-12-29: Short rewrites ask the model that answered last (4 tries); app default 200 lines per request; 3 min clip long lines rewritten (overrun 7 -> 0, late 2 -> 0). Tests 318 passed.
- 2026-12-29: Frame sheets for age/sex, voice bank and voice memory, voice swap panel, per-line sound, phone/hall/room presets; 3 min run with frames (job 10d99d14fe85). Tests 333 passed.
- 2026-12-29: Re-translated the 3 min clip with gemini-4-helium: overruns 11 -> 2, late 7 -> 0; announcer and child have own voices; translation timeout 90 -> 180 s.
- 2026-12-29: Downloaded MLX Whisper large-v3-turbo (now default) and re-dubbed the 3 min clip (job 9cada93e37dc); short passes now reach a high-quota model. Tests 334 passed.
- 2026-12-29: Short lines joined with their neighbour and less slowing; 3 min clip long 5 -> 2, late 3 -> 2. Tests 335 passed.

- 2026-12-29: 24 voice steps and voice polish; new three-tab interface with multi-video queue and outputs tab (344 tests).

- 2026-12-29: folder groups, mirrored video-only output, series reference file, warm batch worker, dark theme only.
- 2026-12-29: cleanup approved by the owner: about 26 GB (unused experiment files, training data, exports, jobs, old translation models, old notes and check scripts) moved to the Trash.
