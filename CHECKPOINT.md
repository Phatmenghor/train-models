# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 21:45

## Done (in git; host 279 passed, Docker 265 passed + 8 skipped before the last two small commits)
- Gemini is the only translator unless the job asks for local. No account or a Gemini failure pauses the job
  with the reason; Resume continues. Provider/model recorded per line. Emotion and shortening via Gemini.
  NOT verified with real Gemini: no account added yet.
- Native Apple Silicon API+worker is the default on this Mac (`desktop/native_ctrl.py`); the job database is
  copied between Docker and native, never shared. `SHADOW_EXECUTION=docker` keeps Docker.
  Separation of 5 min: 154 s native.
- Background level: one gain per film (pause swing 9.6 dB -> 1.0 dB on the 2 min job).
- VoxCPM2 removed. Research: no lighter local Khmer model with proven emotion; candidates Gemini TTS
  (hosted, small free limit), OmniVoice (non-commercial), Seed-VC (voice conversion). None tested.

## Running
- Native API :8600 + worker, desktop app. Job 75bdc618fec7 (5 min) waits at translation.

## Next
1. User adds a Gemini key in Tools -> Gemini (the key pasted in chat should be replaced). Test connection,
   resume 75bdc618fec7, check providers in the log, listen.
2. Then 2 min and 15 min runs, compare with earlier scores.
3. UI pass of every screen in native mode; row selection by background control is unreliable.
4. Needs the user too: authorized modern Mandarin film; native Khmer listener.
