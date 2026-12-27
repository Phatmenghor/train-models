# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 20:45 · branch `main`

## User priorities (latest)
Shadow AI Studio only (never change the old Shadow Translator). Gemini (official API keys the user pastes into
the app; local translator kept until Gemini is proven) with multi-account routing and screens; natural spoken
Khmer; character voices and emotion; cleaner desktop UI; real film tests; remove unused parts only after
verification. Downloads of open models approved; keep 15 GB free; never accept gated terms for the user.

## Done (all in git, host 273 passed, Docker 260 passed before the last disk-check commit)
- Desktop app tested: film start/pause/resume/review, all 13 Tools pages, Khmer mode. Fixed: Docker Pillow,
  windows not refreshing, untranslated line, women dubbed by the male voice, doubled subtitles.
- Separation: `sep-uvr-kara2` used when installed (AI listening 2 min: background 6.5/10, no Mandarin heard).
  Slow in Docker (~6x real time on 4 threads, about half that on 8); ~1.1x native.
- VoxCPM2 does not fit 16 GB (swap 17 GB): stopped. VoxPocket stays optional, native only.
- Recovery: worker killed mid-job resumed and finished; bad/missing/outside-path inputs fail cleanly;
  disk space checked at start.
- 2 min dub overall 3/10 (AI): local translation is the main fault; Gemini untested (no key).

## Running
- 5 min film started from the app (Docker :8600). Desktop app open. Native test instance stopped.

## Next
1. Read the 5 min result and listen. 2. Volume jumps around speech (mix). 3. Consider the native worker
(`compose.native-worker.yaml`) for speed. 4. Movie window overflow, cleanup (VoxCPM2 4.6 GB: ask first).
5. Needs the user: Gemini key (Tools -> Gemini); authorized modern Mandarin film; native Khmer listener.
