# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 19:05. On `main`, pushed.

## Done (host 316 passed. Docker images not rebuilt. Nothing below is human-listened)
- One Gemini request (speaker, emotion, joining, Khmer); Web Bridge in the same format.
- Models discovered and ranked big to small; 429 cooldown/daily, 402/403/404 handling; 90 s / 50 s limits.
- Quota estimate (`shadow/quota.py`): card total, table in the Gemini drawer, resets midnight Pacific.
- Automatic 3 min run on a free-tier key: job `f64dc88b79f4` (translated by gemini-4-helium in 192 s).
- Full 20 min episode render: job `ddd4b014ff96`, QA in `reports/final/QA_2026-12-29.md`.

## Next
1. User listens to the 3 min clip: `data/macos-preview/outputs/later_years_test_3m-f64dc88b79f4/`.
2. That run: fit-to-time pass got no reply (7 lines overrun, 1 line 1.0 s late).
3. UI default is still 600 lines per request; full episodes need about 200 to fit the 90 s limit.
4. Needs the user: replace the Gemini keys that were shown in chat; native Khmer listener.
5. Larger MLX Whisper (large-v3-turbo) not downloaded; ask first. Older `docs/` describe removed engines.
