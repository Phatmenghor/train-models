# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 20:00. On `main`, pushed.

## Done (host 333 passed. Docker images not rebuilt. Nothing below is human-listened)
- One Gemini request (speaker, age/sex, emotion, joining, Khmer) with numbered frame sheets; Web Bridge is text only.
- Voice bank, voice memory, drawer swap/re-voice, per-line emotion/effect in Review.
- Translation waits 180 s per model (gemini-4-helium needed 135 s for 89 lines).
- 3 min best so far: job `10d99d14fe85`, `movie_khmer (7).mp4`: gemini-4-helium text, 8 characters
  (incl. announcer, child), 2 lines over by < 0.15 s, 0 late, -16.0 LUFS / -1.5 dBTP.
  Three duplicate speaker labels were merged and ages set by hand from the video frames.

## Next
1. User listens to that clip and the bank voices.
2. Needs the user: replace the Gemini keys that were shown in chat; native Khmer listener.
3. Some Chinese is misheard by Whisper small (about 0:45); large-v3-turbo (~1.6 GB) not downloaded, ask first.
