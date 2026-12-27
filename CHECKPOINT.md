# Checkpoint (read first; keep under 40 lines, overwrite, do not append)

**Saved:** 2026-12-27 13:43 (+07) · branch `main` · `~/Freelance/train-models`

## Last completed
Voice data imported (`openslr42-km-male`); translation training test done; 30 s film row clean.

## Next, in order
1. Finish shortening film lines: 5 min `3d65b9edb0b3`, then 15 min `cb2d4894e532` (30 s `1036b5527d25` done).
2. `python3 scripts/agent/status.py test` (full tests), then the Docker test service.
3. Check the dashboard rows, update `reports/final/FULL_REPORT_2026-12-27.md`, commit, push.

## Running now (check with `status.py` before acting)
- `scripts/agent/ai_shorten_app_job.py <scratch> 1036b5527d25 3d65b9edb0b3 cb2d4894e532`
- If the script is gone but a film job still shows warnings, rerun it for that job only. It reads the
  current quality report, so finished lines are not redone.
- Docker `api` and `worker` (current code) and the desktop app: reuse them.

## Stale processes and locks
- The worker's queue lock is released by the OS when its process dies, and a restarted worker recovers
  interrupted jobs. The desktop lock is dropped once its process is gone. **Never delete lock files.**
- A job `running` with `worker_alive=False`: confirm no worker process or container, then
  `docker compose --profile cpu up -d worker`.
- Never restart a worker or rebuild while a job is running.

## Stays blocked (do not retry)
Rows 03.2, 03.3 (need person-reviewed data; ALT is news), 07.1, 07.2 (licensed dialogue; CUDA), 09.2 (Khmer
listener), modern film.
