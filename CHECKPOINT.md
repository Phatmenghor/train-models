# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 18:50 · branch `main`

## User priorities (latest)
Shadow AI Studio only (never change the old Shadow Translator). Gemini (official API keys the user pastes into
the app; local translator kept until Gemini is proven) with multi-account routing and screens; natural spoken
Khmer; character voices and emotion; cleaner desktop UI; real film tests; remove unused parts only after
verification. Downloads of open models approved; keep 15 GB free; never accept gated terms for the user.

## Done
- Real desktop UI test (30 s): import path, Start, Pause, Resume, finish, Review Results playback, Settings.
  Found and fixed: Docker API lacked Pillow, so every movie job failed ("Unknown job type").
- Original audio kept away from speech (sensitive VAD; music -3 dB under speech). Antigravity background 4 -> 5/10
  on 5 min; leaks left at 81 s and 178 s. Lines under 75% of their slot are slowed, at most 15% (not yet heard).
- VoxPocket works (torch 2.8 in its venv; 0.22x real time, 1.9 GB RSS plus GPU). Blind AI rating 7.2/10 vs
  VITS 3.4, MMS 2.4; 30 s film with it 4.5/10 (two men sound alike, lines rushed/short). AI, not a Khmer speaker.
- Gemini router, pipeline and screen built; never called for real (no key). Host tests 264 passed.

## Running / local
- Docker app :8600 rebuilt with current code except the last audio/timing commit. Desktop app open.
- Native test API :8601 + worker (`SHADOW_DATA=data/experiments/native`, VoxPocket enabled).

## Next
1. Distinct, stable character voices; finish duration control; separation comparison (Demucs, RoFormer).
2. UI: all 13 Tools pages open (user allowed full control once). Fixed: open windows never auto-refreshed;
   untranslated line in Khmer mode. Left: duplicate subtitle in player, Movie window overflows, voice result has
   no play button. NLLB test line was wrong (scarf -> shirt, question half dropped).
3. Rebuild Docker, run Docker tests; 2/5/15/30 min and full films through UI; fault injection; cleanup.
4. Needs the user: Gemini key in Tools -> Gemini; authorized modern Mandarin film; native Khmer listener.
