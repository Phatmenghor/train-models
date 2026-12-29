# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 19:35. On `main`, pushed.

## Done (host 333 passed. Docker images not rebuilt. Nothing below is human-listened)
- One Gemini request (speaker, age/sex, emotion, joining, Khmer), with numbered frame sheets
  (`shadow/contact_sheets.py`, setting "Send frames to Gemini"). Web Bridge stays text only.
- Voice bank (`shadow/voice_bank.py`, 8 designed starters + imports with permission), voice memory
  (`series/<film>/voice_memory.json`), drawer swap/re-voice, per-line emotion/effect in Review.
- Foreign letters and repeated reply fields are kept out of the Khmer.
- Models ranked big to small; after two silent ones the high-quota models are asked.
- 3 min with frames: job `10d99d14fe85`, `movie_khmer (5).mp4` (translated by gemini-3.5-flash-lite:
  11 overrun, 7 late, max 0.78 s). Better timing, older voices: `f64dc88b79f4/movie_khmer (2).mp4`.

## Next
1. User listens. In `10d99d14fe85` the announcer (lines 69-70) and child (82-83) are wrongly "older woman":
   change their speaker in Review, then pick a bank voice and re-voice.
2. Needs the user: replace the Gemini keys that were shown in chat; native Khmer listener; audition bank voices.
3. Larger MLX Whisper (large-v3-turbo) not downloaded; ask first. insightface/mediapipe not added.
   Older `docs/` describe removed engines.
