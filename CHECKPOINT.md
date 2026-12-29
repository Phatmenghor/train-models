# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 17:20. On `main`, pushed.

## Done (host 296 passed. Docker images not rebuilt. Nothing below is human-listened)
- Compact Gemini translation with time limits, strict merge (fixed: echoed speaker codes), 503 backoff, Web bridge.
- Voice cast, speaker merging (new renders), Khmer interface, smoother mix, MLX Whisper.
- Only the newest episode render is kept: job `ddd4b014ff96`; QA in `reports/final/QA_2026-12-29.md`.
- Old runs, test clips and old voice models deleted at the user's request.

## Next
1. User listens to the showcase and highlights under `data/macos-preview/outputs/in_later_years_ep1_20m-ddd4b014ff96/`.
2. A new render would apply speaker merging (31 -> 21) and Gemini age/gender; check by ear.
3. Needs the user: replace the Gemini key pasted in chat; native Khmer listener.
4. Older docs under `docs/` still describe removed engines.
