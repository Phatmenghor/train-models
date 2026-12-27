# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 19:45 · branch `main`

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

- Since 18:50: per-character pitch offsets; women get the female voice (app dubbed a woman as a man);
  player no longer doubles burned subtitles; separator `sep-uvr-kara2` used when installed (blind AI: 7/10,
  Spleeter 3/10; ~1.1x real time, 2.9 GB). Host 271 passed; Docker 259 passed before the last two commits.

## Running / local
- Docker app :8600, desktop app, native API :8601 + worker. VoxCPM2 downloading to
  `data/experiments/voices/voxcpm2` (revision 7936080b; Khmer listed, Apache-2.0, 2B; check audiovae.pth first).

## Next
1. Finish 2 min rerun (job 0f64c38beff0), then 5 min through the app; listen.
2. VoxCPM2 safety check, then same ten lines as VoxPocket (may not fit 16 GB).
3. Fault injection/recovery, Movie window overflow, voice-test play button, cleanup, report.
4. Needs the user: Gemini key in Tools -> Gemini; authorized modern Mandarin film; native Khmer listener.
