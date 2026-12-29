# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 19:20. On `main`, pushed.

## Done (host 318 passed. Docker images not rebuilt. Nothing below is human-listened)
- One Gemini request (speaker, emotion, joining, Khmer); Web Bridge in the same format.
- Models discovered and ranked big to small; 429 cooldown/daily, 402/403/404 handling; 90 s / 50 s limits.
- Quota estimate (`shadow/quota.py`): card total, table in the Gemini drawer, resets midnight Pacific.
- Automatic 3 min run on a free-tier key: job `f64dc88b79f4` (translated by gemini-4-helium in 192 s).
- Full 20 min episode render: job `ddd4b014ff96`, QA in `reports/final/QA_2026-12-29.md`.

## Next
1. User listens: `data/macos-preview/outputs/later_years_test_3m-f64dc88b79f4/movie_khmer (2).mp4`
   (long lines shortened: 0 overrun, 0 late).
2. Needs the user: replace the Gemini keys that were shown in chat; native Khmer listener.
3. Larger MLX Whisper (large-v3-turbo) not downloaded; ask first. Older `docs/` describe removed engines.
