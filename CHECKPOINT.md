# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-29 14:15

## Done (in git; host 290 passed. Docker images not rebuilt)
- Gemini translation verified on real films (5 min: gemini-4-helium 42/42; 2 min: 145 s end to end).
- All-in-one is the default: no server, port, daemon or Docker (`desktop/service.py`, `desktop/runner.py`,
  one process per job). `SHADOW_MODE=server` keeps the old arrangement. Guide: `docs/ALL_IN_ONE.md`.
- Router Connect Hub (`desktop/hub/`): frosted-glass blueprint, fits 1280x720, inspector drawer, terminal bar,
  batch folder, output folder, dark/light.
- VoxCPM2 4-bit MLX engine added (`tts-voxcpm2`). The full PyTorch VoxCPM2 does not fit 16 GB.

## Running
- Weights downloading to data/experiments/voices/voxcpm2-4bit (then register + try it). No app running.

## Next
1. Register `tts-voxcpm2`, synthesize Khmer lines, record time and peak memory, listen.
2. Real app: one film end to end through the hub.
3. 15 min film (cancelled by the user), Antigravity listening result for the 5 min film not yet read.
4. Needs the user: replace the Gemini key pasted in chat; authorized modern Mandarin film; native Khmer listener.
