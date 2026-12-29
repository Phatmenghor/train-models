# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 16:25. On `main`.

## Done (host 293 passed. Docker images not rebuilt. Nothing below is human-listened)
- Gemini: one compact `id|speaker|chinese` request, strict merge, backoff 5/12/25 s, two-half fallback,
  per-job `translation_cache/`, Gemini Web copy/paste in the hub drawer.
- Whisper small on the Apple GPU when `data/experiments/asr/venv-mlx-whisper` exists (58 s -> 42 s on 5 min).
- Voice cast per character (`voice_cast.json`, presets, similarity warning). Cloning film actors is off unless
  the user confirms permission. No spoken emotion text.
- Mix: -16 LUFS per line, 20 ms fades, 7 dB ducking, speed ceiling 1.15x/1.18x, soft subtitles, `-c:v copy`.
- Cleanup at the user's request: old runs and test clips deleted (20.9 GB, list in
  `data/macos-preview/reports/cleanup-2026-12-29.txt`; DB backup beside the database).

## Running
- Episode job `475626ef6961` (old voices/mix, new translation), then a new job with the new voices and mix.

## Next
1. When the newest job completes and checks pass, delete the episode outputs/jobs of `322dd8160072` and
   `475626ef6961` (approved: keep only the newest episode).
2. Report: stage times, RTF, peak RAM, speakers, late starts and worst lines, highlight clips, showcase.
3. Needs the user: replace the Gemini key pasted in chat; listen; native Khmer listener.
4. Older docs under `docs/` still describe removed engines.
