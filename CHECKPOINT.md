# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 15:10. Branch `wip/voxcpm2-gemini-only` (not merged into `main`).

## Done (host 278 passed. Docker images not rebuilt)
- Films use only VoxCPM2 (4-bit MLX) and Gemini. VITS, MMS, VoxPocket, voice training and the local film
  translator are removed. M2M100/NLLB translation lab kept.
- Separation, transcript and speaker turns are reused per film (`data/cache/stems/`).
- Per-line RTF, total time and voice worker peak memory are logged.
- Real 30 s film: 101 s first job, 31 s second. Five-character test and 5 minute figures:
  `reports/final/VOXCPM2_2026-12-29.md`.

## Next
1. User listens to `data/experiments/voices/five_characters/`.
2. Merge the branch into `main` if the voices are good.
3. Needs the user: replace the Gemini key pasted in chat; authorized modern Mandarin film; native Khmer listener.
4. Older docs under `docs/` still describe removed engines.
