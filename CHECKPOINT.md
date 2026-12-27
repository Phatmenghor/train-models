# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 evening · branch `main`

## User priorities (latest)
Shadow AI Studio only (never change the old Shadow Translator). Gemini (official API keys the user pastes into
the app; local translator kept until Gemini is proven) with multi-account routing and screens; natural spoken
Khmer; character voices and emotion; cleaner desktop UI; real film tests; remove unused parts only after
verification. Downloads of open models approved; keep 15 GB free; never accept gated terms for the user.

## Done
- Burned-in Khmer subtitles by default; per-character casting; optional VoxPocket voice (README) behind
  `SHADOW_VOXCPM_PYTHON`; `shadow/gemini.py` router core (tests). Host 259+ passed.

## Running / local
- `data/experiments/voices/`: VoxPocket (older open release) and two Khmer ASR checkers downloading
  (`logs/fetch*.log`); venv with voxcpm 2.0.3. Files safety-checked (safetensors; pickle is tensors only).
- Native test API :8601 + worker (`SHADOW_DATA=data/experiments/native`), 15 min job 4dcfa52a2936 done.
- Research: reports/research/.

## Next
1. Connect Gemini to pipeline + API; desktop Gemini screen (Codex, worktree).
2. Register VoxPocket, benchmark voices, A/B samples; character voices; separation comparison.
3. Re-render 30/120/300/900, listen, update report. Scores so far: 4, 5.5, 3 /10 (before these changes).
