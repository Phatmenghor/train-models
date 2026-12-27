# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 evening · branch `main`

## User priorities (latest)
Natural spoken Khmer and realistic voices for every film: evaluate VoxPocket-v6 (muyleanging), Khmer ASR
round-trip (sengtha/whisper-base-khmer), character voice profiles, emotion, dialogue adaptation, burned-in
Khmer subtitles by default, A/B samples, unseen-film tests. No full training, no paid/cloud inference.

## Done, uncommitted until host tests pass
- Burned-in captions: `shadow/captions.py` (Pillow+raqm overlay; Mac ffmpeg has no libass), UI choice
  "Subtitles in the video", default Khmer. Desktop "&" labels fixed. Per-character casting in ai_review_job.py.
- Docker tests: 240 passed, 7 skipped.

## Running (check before acting)
- Native test API :8601 + worker (`SHADOW_DATA=data/experiments/native`): 15 min job 4dcfa52a2936 re-voicing
  with 5 named characters; then AI shortening.
- Codex's pipeline proposal in scratchpad worktree `wt-pipe` (branch agent/codex-pipe), being checked on the
  15 min audio (VAD-free recovery of quiet Mandarin). Line-pitch casting there is doubtful: men measure 170+ Hz.
- Research notes: scratchpad research_khmer.md, research_voxpocket.md (copy findings into reports/).

## Next
1. Apply text/speaker corrections (scratchpad claude_review.json) + CAST=1 to 30/120/300; re-render.
2. Voice benchmark (needs user's OK to download model weights).
3. Listening scores so far: 30 s 4, 2 min 5.5, 5 min 3 /10 (flat robotic delivery, shared male voice,
   some Mandarin bleed at 5 min 1:14-1:22, 2:58). Never report these films as cinema quality.
4. Full tests, update reports/final/FULL_REPORT_2026-12-27.md, HISTORY.md, commit, push. Never commit data/.
