# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 14:15

## Done (in git; host 293 passed. Docker images not rebuilt)
- All-in-one is the default: no server, port, daemon or Docker. One process per job. `docs/ALL_IN_ONE.md`.
- Router Connect Hub (`desktop/hub/`): glass blueprint, SVG icons and emblem, hover previews, live progress
  and load, inspector drawer, terminal bar, batch, output folder, dark/light. Fits 1280x720.
- VoxCPM2 4-bit (`tts-voxcpm2`) installed and working: footprint 5.4 GB, about real time on short lines.
- Real end to end in the new app, 30 s film (job 7b9368b907dd): 164 s, Gemini 3.7 flash 11/11, no problems,
  4 lines overran their time (VoxCPM2 speaks slower than the VITS voices), 2 flagged.

## Running
- Desktop app.

## Next
1. User listens to the VoxCPM2 voice (data/experiments/voices/voxcpm2-test/ and the 30 s film).
2. Fix VoxCPM2 overruns (shorter translations or faster pace), then a 2 and 5 minute run.
3. 15 min film (cancelled by the user); Antigravity review of the 5 min film not yet read.
4. Needs the user: replace the Gemini key pasted in chat; authorized modern Mandarin film; native Khmer listener.
